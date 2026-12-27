# Window-based MoE admission and bounded HIP expert streaming

Review branch: `feature/moe-cache-prefill`. Production `codex-compat` is not changed.
The `21ddbbac` hardware run validates redirected prefill and lower peak device
allocation on the supplied workload. The additional decode/verify and transfer
pipeline package below still needs numerical and performance validation on GPUs.
The branch includes the earlier, default-off `LLAMA_MOE_MEASURE` build instrumentation.
No new application option, runtime environment variable or cache budget is introduced.

## Why replace the first experiment

The hardware comparison of `82478ef` and `085c722` showed that removing expert D2D
copies alone was insufficient: warm prefill fell from 448.03 to 318.72 tokens/s,
although D2D bytes fell by about 97% and GPU0 compute reservation fell by 500.72 MiB.
The shortcut passed physical cache slot IDs to ordinary `MUL_MAT_ID`. A shared bank
of 3202 slots then became a 3202-expert execution grid for a 512-expert model, also
changing tile selection. Admitting every prefill miss caused cross-layer churn.
These measurements describe the **old experiment**, not this implementation.

## Execution and ownership

The router, expert ranking, FFN activation, LoRA, Hadamard transform, weight scales
and output reduction retain their existing semantics. One host planner observes
all supported cached requests. The configured resident banks and their capacities
remain in place; SLRU admission/eviction is replaced by window-based demand.

Large requests retain the slot-map copy boundary: it reads the selected IDs and
synchronizes that backend once per layer. Supported requests with at most eight
queries instead resolve slots on the GPU and notify a host admission worker.
Both use the same policy and three weight classes:

| Class | Weight location | Work-weight copy |
| --- | --- | --- |
| Resident hit | Existing cache slot | None |
| Admitted miss | Upload directly to its final cache slot | No staging-to-cache bounce |
| Bypassed miss | At most 32 experts in shared device scratch | Reused after its readers |

Every resident selected by the layer is pinned through all its gate/up/down
operations. Admission fills all weight banks of the expert bundle. A host
slot-map callback synchronizes the owning backend before eviction; a device miss
is published only after the preceding layer's readers have completed on its stream.
Admission ranking and physical placement are separate: ascending admitted experts
are placed in ascending freed slots to retain coalesced H2D copies. Consecutive
bypassed experts are uploaded together too.

Large-batch placement is fixed when the context is created. On Linux, supported
HIP devices expose a PCI bus ID; sysfs provides each link's speed ceiling and
negotiated width. Resolve the endpoint symlink and follow its PCI bridge parents;
the smallest link product on that path determines the estimate. For a partially resident group, compare the owner's estimated
uncached transfer cost with full host streaming on a faster link. Redirect only
when `faster_link * (total_experts - slots) > owner_link * total_experts`.
Unknown links, equal links, complete banks, and selections wider than 32 experts
retain local placement. This is a static transfer-cost estimate, not a measured
bandwidth or a guarantee for every router distribution or PCIe topology.
Speed parsing uses the C locale. If an endpoint or PCI parent has unreadable or
invalid link data, the whole path is unknown rather than skipping a possible
bottleneck. Startup reports the limiting PCI device and its speed/width once per
supported GPU, or explicitly reports unknown topology.

Redirected groups use the same streaming operation and a typed view of the
destination's bounded scratch. They do not copy a remote cache bank or upload
prefill admissions into it. All selected weights are streamed from host memory;
the remote bank remains available for small decode/verify. Demand is still
observed for admission on later local requests. Local groups retain direct cache
reads, direct admission and miss staging. Startup logs announce each owner's
prefill execution device. No peer access or remote weight cache is introduced,
and the graph cannot switch execution devices during a request.

For more than 32 query tokens, the process-local `MUL_MAT_ID_STREAM` operation
consumes **logical model IDs**, a lookup dependency and a backend packet callback.
Each packet supplies a logical-ID-to-weight-address table, a compact active list,
its routed row count and maximum rows per expert. Packet zero covers resident and
newly admitted experts. Remaining packets cover at most 32 bypassed experts each.
Pointers and active lists are GPU-resident during execution. Their host upload
sources are distinct for every bank/packet and survive until the next routing
synchronization, including when the optional malloc-stage-pool filter excludes
metadata.

MMQ builds its logical routing table and quantizes activations once per matrix
operation, then launches only active experts, using their real weight addresses.
Tile selection uses the model's expert count, never the resident bank capacity.
MMB similarly converts activations and builds routing once; per-packet descriptors
contain logical expert IDs and use the packet's routed rows, not all cache slots.
Neither kernel changes weight dequantization or dot-product arithmetic. Separate
compile-time indirection specializations preserve the legacy MMQ/MMB kernels.
The mixed IQ3_S model's IQ3_XXS, IQ2_S, Q2_0, IQ4_NL and IQ4_XS banks use existing
native MMQ formats; MMB remains selected by its existing shape/type predicate.

Gate/up/down are ordinary separate graph operations, or the existing merged
`gate_up` weight operation. A staged weight matrix is uploaded once when that
operation consumes it. Two bounded lanes overlap the next upload with the current
packet's computation; ready/consumed events protect every lane's storage and metadata.
This implementation does not add a streaming-specific gate+up/GLU
fusion or split one FFN into a separate scheduling subsystem.

The GGML graph and reservation remain fixed for a given shape. Runtime packet
counts do not add graph nodes or reserve full expert working tensors. These splits
execute outside HIP graph capture because their H2D uploads and launch counts vary.
Small decode/verify retains graph eligibility, including the device lookup wait.

## Demand window and small batches

Each `(layer, expert)` counts repeated requests for its weights, rather than raw
token assignments. Two windows use sixteen capped counters, each covering 4096
advancing positions in 256-position slices. One sees all requests; the other
advances only with batches of at most 32 tokens. A long prefill therefore cannot
expire recent decode/verify demand. Each window weights its newest four slices
four times more strongly. Scores order latency-window demand first and total
demand second: `latency_score * 421 + total_score`, where 420 is the maximum
single-window score. There is no fixed partition of resident storage.
Token assignment frequency is only a tie-breaker, after demand and recency.
A miss must exceed the weakest unpinned resident's score by more than
`max(1, resident_score/8)` to replace it; an empty slot accepts immediately.

The clock follows sequence position progress, independently per sequence. Revisiting
positions during verify or rollback does not advance it repeatedly; the same
progress stamp cannot increase an expert's demand counter again. The two windows
have separate request stamps, so a first small request can record latency demand
even if prefill already visited that position. A prompt at position zero after previous forward progress begins another segment. This is a conservative progress proxy,
**not** an accepted-token oracle: a first speculative visit can count demand and
advance the high-water mark by its lookahead. Policy state is performance metadata
and is not serialized with KV checkpoints. Restoring a nonzero prefix does not
rewind this clock; demand may therefore adapt more slowly until progress resumes.
No speculative result, token acceptance decision or saved KV content is changed.

For up to 32 tokens, if the worst-case selection fits, the same policy chooses
victims but guarantees residency of the current selection. This avoids inserting
packet uploads or disabling graph capture on the latency-sensitive MMVQ path.
Admission hysteresis/bypass applies to the streaming plan; these small requests
can force admission. An all-hit plan returns before building a victim heap. Miss
plans use a minimum heap rather than sorting all cache slots. Small groups that
cannot guarantee residency use the existing host-weight fallback.

## Memory, fallback and limits

The additional persistent device scratch is bounded by:

```
2 * 33 * largest_single_weight_matrix_bytes_per_expert_on_device
+ 2 * max_logical_experts_on_device * (sizeof(uint64_t) + sizeof(int32_t))
+ sum(cached_streaming_layers * logical_experts * sizeof(int32_t))
+ backend alignment
```

Each execution device has two 32-slot scratch banks with one read-padding guard each, shared
across layers and gate/up/down banks. They are not complete expert bundles per
layer. Resident bank budgets are unchanged. Both allocations are included in
`llama_context::memory_breakdown()` and reported separately at initialization.
The scratch is outside the configured resident-cache budget; increasing the
resident cache should wait for measured peak VRAM on the real model.

Supported streamed operations eliminate their full-layout temporary expert-weight
inputs and cache-hit D2D copies through `sched_copy_experts()`. They retain
activations, routing tables, and MMQ/MMB scratch. This is an allocation/dataflow
property; a whole-process VRAM delta cannot be inferred by summing logical tensor
sizes. Existing conservative attention-mask reservations are untouched.

Initial automatic streaming is restricted to RDNA3.0 wave32 HIP, contiguous native
MMQ quantized weights, K aligned to their native quantization block, M divisible
by 128, at most 32768 logical
experts and fewer than 65536 routed rows. MMB retains its existing requirements.
Unsupported types (including separate-scale FP4), activation layouts/precisions,
backends and zero-budget groups use the existing host-weight path. The operation
is never sent to RPC: the client and server reject its process-local callbacks.
CPU supports a scalar test oracle; model construction enables streaming only on
supported HIP devices. Vulkan uses the existing operations.

Small-batch work stays on the bank's owning GPU; large-batch placement follows the
link estimate above. There are no cross-device cache reads. Small misses owned by
the 7800 XT still upload over its x4 link. A nonblocking upload stream overlaps
large packet transfers with computation, without changing the cache's capacity.
The SSD prompt cache, mmap malloc-stage-pool workaround, DFlash device inputs,
Vision, prompt-tail ingest and checkpoint/rollback mechanisms are not modified.

## Validation and current evidence

The initial implementation was validated in CPU Release with measurement enabled
and disabled, including the RPC backend, three targeted CTest entries and ten
measurement/runner tests. Subsequent sections record each revision's checks.
An official ROCm SDK is now available for compilation, but no GPU is available;
kernel numerics and end-to-end speed/VRAM remain hardware gates for new changes.

- Window-policy tests: 2000 mixed plans, duplicate routes, pinned hits, cross-layer
  eviction, forced admission, bypass beyond capacity, hysteresis, retry suppression,
  sequence progress/reset, expiration and 4096 scalar-vs-packed score comparisons.
- `test-moe-stream`: 27 CPU numerical cases across Q8_0 and all six expert formats
  observed in the supplied mixed model. Noncontiguous/reversed resident slots,
  unsorted logical routes, 8/16/32-slot packets, incomplete tails, broadcast/up and
  down inputs, and an empty resident packet/all-temporary selection are covered. Six cases use
  K=640 for Q8_0, IQ4_NL and Q2_0, the last two matching the real down-bank formats.
  NMSE is at most 7.2e-15; maximum absolute difference is 3.06e-5. Activations are
  exactly representable in Q8 and BF16 to isolate routing/address correctness.
- Quantized Qwen4Exp CPU fixture with expert FFN width 640: exact logits (NMSE 0) for prefill 64/512/1024,
  decode/verify 1/4/8, checkpoint restore and warm-cache sequence reset. It explicitly
  skips GPU-cache execution when no supported device exists.
- Existing measurement analysis tests include staging H2D bytes; host enqueue times
  remain distinct from GPU durations.

A sanity replay of the supplied `085c722` measurement trace with unchanged group
capacities/bundle sizes predicts 71.94 GiB cold and 65.26 GiB warm prefill expert
uploads, compared with the trace's 139.66/103.59 GiB. This replay uses recorded route
histograms and a graph-width token-clock proxy; positions and accepted/rejected
verify histories were not recorded. It models neither DMA/compute overlap nor
kernel, planning or graph costs. It is an admission-policy estimate, not a measured
bandwidth, throughput or acceptance result, and is not the perfect-future oracle.

## One focused hardware round

Use the normal ROCm 10.1 build configuration with both `gfx1100;gfx1101` targets.
Build `llama-server`, `test-moe-stream` and `test-llama-archs`.

```sh
./build-rocm/bin/test-moe-stream --backend ROCm0
./build-rocm/bin/test-moe-stream --backend ROCm1
./build-rocm/bin/test-llama-archs --test-moe-cache-policy -s 42
./build-rocm/bin/test-llama-archs --test-moe-cache-prefill -s 42
```

The kernel fixture compares streamed results with the ordinary operation **on the
same GPU**, before testing integrated model/cache behavior. It exercises MMQ for
64 tokens and MMB where applicable for 512 tokens. The model fixture checks
single/unequal/zero budgets, local/redirected placement, prefill and decode/verify, state
restore and sequence reset. Its printed logit tolerance is NMSE <5e-4; that is not
an acceptance guarantee for the production model.

After correctness passes, compare production `82478ef` and this branch with the
existing [measurement suite](moe-measurement.md), holding `15200,9600` MiB cache
budgets, tensor split, malloc pool, context and batch configuration constant.
`085c722` is the known regressing intermediate experiment, not the performance
baseline. Keep SSD/RAM prompt reuse disabled for the controlled cold/warm prefill
comparison, without deleting the on-disk prompt cache. Test SSD restore normally
in the production-model compatibility check.

Report uninstrumented throughput first, then measured H2D/D2D bytes and routing /
planning host times, and profiler kernel durations, allocation lifetimes and peak
VRAM separately. Measurement builds emit `hybrid_plan`, `admission_h2d` and
`stage_h2d`; the analyzer counts both H2D classes. Verify DFlash acceptance and
Vision/tail/checkpoint behavior on the real model. Do not infer a speedup from the
isolated kernels or a lower byte count. Do not merge to `codex-compat` before that
review.


## 2026-10-30: correct the inactive K=640 dispatch

The two `moe-stream-ab-20261030-074022-834702` and
`moe-stream-ab-20261030-074408-198202` handoffs do **not** benchmark active expert
streaming. Their server build IDs are `82478ef` and `a4aaa9b` as intended, and the
candidate emits the new `hybrid_plan` records. However, it reserves no bounded miss
scratch, emits no `stage_h2d`, and still emits 705 `work_copy` records per request.
Both profiled device allocation peaks are identical between baseline and candidate.

The cause is an overly restrictive implementation guard: the whole cache group
required K to be divisible by 256, copying MMB's limit into streaming eligibility.
The actual model has `n_embd=2560` and expert FFN width 640. Every down projection
therefore has K=640, excluding the complete group even though its IQ4_NL/Q2_0
format is valid for the existing MMQ kernel. MMB's inability to execute that one
matrix must not disable MMQ streaming for the layer.

The corrected model and HIP guards share `ggml_moe_stream_weight_supported()`.
They require the format's native block alignment; MMB keeps K % 256 and declines
K=640 independently, routing those operations to MMQ. No dot-product arithmetic,
router policy, cache size or runtime switch is changed by this correction. The
model fixture now uses FFN width 640 rather than 512, including Q8_0 gate/up and
down weights. Kernel fixtures cover K=640 at 64/512 queries, mixed resident and
staged weights and an all-temporary plan. They assert the same shared eligibility
predicate used by model construction and HIP supports-op.

For example, the first handoff's large-prefill-only transfer counts are:

| Metric | Baseline | Inactive candidate |
| --- | ---: | ---: |
| Cold expert H2D | 146.7583 GiB | 146.7583 GiB |
| Warm expert H2D | 104.5918 GiB | 104.5996 GiB |
| Warm cache-to-workspace D2D | 46.3959 GiB | 46.3959 GiB |

These figures exclude decode/verify. The runner's overview combines whole-request
host bytes with uninstrumented timings, so those columns must not be mistaken for
prefill-only transfer measurements. The first baseline's cold prefill (223.53 t/s)
was much slower than the same baseline binary in the second session (348.61 t/s);
its apparent +55.82% candidate gain is not evidence for this inactive streaming
path. In the second session warm prefill differs by only +1.65%. Different cold
completion hashes and DFlash work prevent a clean generation comparison too.

The checked-in runner has automatic activation gates:

```sh
python3 scripts/moe-measure/stream-ab.py --profile
```

It uses the same four build directories and existing Fish templates/request. It
requires bounded scratch on every cache GPU **before** submitting candidate
requests, then requires `hybrid_plan`, no `work_copy` in either request and cold
`stage_h2d`. This is specific to the suite's Flash-Next setup; intentionally testing
a model/configuration that falls back requires a different workload, not treating
that fallback as a streaming result. The checks reject both submitted inactive
archives and accept a synthetic active trace; a partial GPU activation is rejected.
The original uploaded runner can still produce timings, but does not enforce these
gates. Rebuild the two candidate directories after pulling the fix. Run the two
GPU numerical fixtures and integrated model test above before the next A/B round;
the inactive runs establish neither new-kernel numerical correctness nor its
throughput or VRAM benefit.

Correction validation: CPU Release with measurement enabled; all three targeted CTest
entries pass (27 packet comparisons, policy invariants and the FFN-640 model fixture).
All ten analyzer/profile/runner unit tests pass, including preserving the handoff
when activation fails before candidate requests complete. No HIP SDK or GPU is available
in the implementation environment, so the corrected GPU dispatch, GPU numerics
and resulting end-to-end performance/VRAM changes remain unverified here.


## 2026-10-30: active streaming exposes a poisoned read guard

The `moe-stream-ab-20261030-085959-917988` handoff proves active streaming on both
GPUs: each reserves 29.01 MiB of bounded scratch, and the candidate emits
`stage_h2d` with no `work_copy` or expert D2D records. However, every candidate
request accepts **0 of 375 draft tokens** and produces repeated `必究` characters.
The baseline produces coherent text and accepts 78/144 or 83/130 draft tokens.
This is a correctness failure. Neither the roughly 900/1277 tokens/s cold/warm
prefill nor the 20.18/10.61 GiB whole-request H2D totals are a valid performance
result for the intended workload.

The first cold prefill graph has exactly matching baseline/candidate router
histograms through layer 20. Starting at layer 21, all 1024 queries select only
experts 0..9; later layers remain collapsed. For GPU1's large batches that means
only 10 distinct experts per layer instead of hundreds. Much of the apparent
transfer improvement therefore comes from corrupted routing, not useful reuse.
The fixed graph allocation still shows the intended main GPU0 compute reservation
change, 1176.75 -> 676.03 MiB, with 29.01 MiB extra staging on each device. A valid
end-to-end VRAM/speed conclusion must wait for correct production-model execution.

A concrete staging-padding bug explains how non-finite outputs can arise. MMQ
loads complete K tiles. K=640 leaves a final partial 256-value tile, so its weight
loads can reach beyond the last row of the last staged matrix. Null activation
padding does not neutralize a NaN/Inf weight scale: IEEE multiplication by zero
still produces NaN. The bank's extra expert was cleared at initialization, but
reusing the same raw storage for different matrix sizes/formats can put old
quantized payload into that guard. In particular, a 460800-byte Q2_0 down expert
can follow a 627200-byte IQ3_XXS up expert. Its new end lies within the old payload,
whose bit fields need not be valid finite Q2_0 scales.

The packet contract now exposes the staging read guard (one expert immediately
after the current payload). Both HIP consumers clear it with `cudaMemsetAsync`
on the executing backend stream, after the packet's uploads and before its
kernels. Resident cache packets do not clear or copy their weights. The existing
33-slot allocation already covers the guard, so no extra VRAM, host staging cache,
feature switch, or host synchronization is added. CPU's packet oracle implements
the same guard contract. Matmul arithmetic is unchanged.

Regression coverage now poisons the staging payload and guard with 0xff **before
every packet**, including the last short packet, then checks finite/equivalent
outputs and a zero guard. This models reuse across quantized matrices rather than
freshly cleared test storage. A separate CPU test dequantizes padded K=640 tiles
for Q8_0, IQ4_NL and Q2_0: it reproduces NaNs from poisoned scales times zero and
restores finite tails by clearing the guard. The 27 packet comparisons, policy
and FFN-640/checkpoint fixture, and ten Python tests pass in CPU Release. The
previous Q8_0 model test on two GPUs passed with NMSE 5.00462e-13, but it did not
exercise poisoned mixed-format reuse; that earlier pass is not validation of this
correction on the real model. The captured trace has no intermediate floating
point tensors, so the exact first corrupt GPU tensor remains unobserved.

The runner now rejects a candidate with at least 32 drafted tokens and zero
accepted tokens immediately after that response, retaining the response and
handoff. It no longer continues to call that run a completed performance result.
Rebuild both candidate directories, rerun `test-moe-stream` on ROCm0/ROCm1 and
the integrated model test, then use the same guarded A/B suite. The padding fix
has not been executed on a GPU in the implementation environment, and production
DFlash acceptance, output correctness and the performance/VRAM measurements must
be rechecked before merge. No change has been merged to `codex-compat`.

## 2026-10-30: keep streaming off the slow link and preserve generation demand

The `moe-stream-ab-20261030-095410-184302` archive identifies the candidate as
`58c330f`. Its cold uninstrumented response matches the baseline's completion hash
and 78/144 accepted drafts. Warm responses differ (83/130 versus 78/144), so decode
throughput is not an equal-work comparison. The candidate's warm prefill is still
3.00% slower, 436.78 versus 450.27 tokens/s; warm request wall time is 4.30% longer.
Removing D2D copies is insufficient to claim a speedup.

Host expert accounting in `02-measure` separates two problems:

| Expert traffic, GiB | Baseline | `58c330f` |
| --- | ---: | ---: |
| Cold large batches, ROCm0 | 146.7562 | 41.3732 |
| Cold large batches, ROCm1 | 0 | 30.5674 |
| Warm large batches, ROCm0 | 107.7442 | 37.6787 |
| Warm large batches, ROCm1 | 0 | 27.5710 |
| Warm small batches, both GPUs | 0.3389 | 13.3917 |
| Warm expert D2D | 43.3012 | 0 |

The baseline executes all large host-expert matmuls on ROCm0. Streaming instead
anchored 85 of 235 large layer batches on ROCm1. On this machine that GPU is behind
an x4 link. Whole-process profiler H2D duration sums change from 10.9025 to 4.3733
seconds on GPU0, but from 1.6968 to 11.4087 seconds on GPU1. These sums include
initialization, both requests and draft work; they are not isolated prefill costs
and must not be added to claim an end-to-end delta. The profiler timestamps also
have a different epoch from the runner's monotonic request timestamps; directly
joining them by multiplying request microseconds by 1000 would be incorrect.

For roughly half-resident groups and a fourfold link difference, the static
transfer estimate now selects ROCm0 streaming for ROCm1-owned large batches.
Local ROCm0 cache hits still compute in place. ROCm1's resident banks and budgets
are unchanged; decode/verify still uses them directly. Redirected prefill observes
demand but does not evict from or admit into that remote bank. It deliberately
streams more host bytes over the faster link instead of requiring slow-link
uploads to save bytes. This is not remote cache-hit execution or a peer-copy path.
The same bounded operation handles both placements. No attention arithmetic,
expert routing or dequantization kernel is changed.

The original all-token window also aged cold decode history out during the next
5121-token prefill. A separate small-batch progress window and priority preserve
that demand, while new local small requests can still replace stale residents.
This is a replacement-policy correction, not restoration of SLRU or a new cache.
Neither window repeatedly rewards speculative revisits to the same progress
stamp; neither claims to know which speculative tokens will eventually be accepted.

An offline replay consumes all 5220 routing/plan pairs from the candidate's
instrumented process, including initialization and both requests. Group capacities
are 1600/1066/3202/532/1333/265 on ROCm0 and 260/2089/782/1044/260/260 on ROCm1.
The unchanged policy reproduces every recorded hit/admission/temporary count
exactly. Replaying the correction with the same route histograms predicts warm
small-batch H2D of 3.3809 GiB instead of 13.3917 GiB, and large-batch H2D of
99.7135 GiB, entirely on ROCm0, instead of 65.2497 GiB split across both GPUs.
This uses the actual C++ planner, not a Python policy reimplementation. Small-batch
progress is reconstructed from changes of the recorded all-token clock; accepted
positions are not in the trace. Frozen routing, timing, overlap and future GPU
numerics are not simulated. These are policy/placement estimates, not measured
throughput or an acceptance guarantee. The warm decode estimate still exceeds the
baseline's 0.3389 GiB; that remaining gap is not hidden as a solved problem.

There are still no full expert work tensors or expert D2D copies on supported
streamed operations. The remote placement uses only tensor metadata views of the
already allocated scratch. If all ROCm1 groups redirect as estimated here, its
29.01 MiB scratch allocation disappears and ROCm0 keeps one shared 29.01 MiB bank.
Compute-buffer high-water marks and whole-process peak VRAM require a new hardware
run; the previous roughly 500.72 MiB main-GPU compute-buffer saving is not a new
measurement for this revision. Conservative attention-mask reservations remain.

Validation in the implementation environment: CPU Release with measurement enabled;
all three targeted CTest entries pass. The 27 poisoned-packet comparisons now also
exercise typed scratch views with empty resident packets and no separate working
bank. Policy tests cover topology crossover, full/unknown-link fallback, independent
progress clocks, retry suppression, decode protection through long prefills,
expiry and observation without remote-bank mutation. The model fixture retains
prefill/decode/verify and checkpoint/reset checks; GPU configurations now report
`redirected` counts separately. All eleven Python tests pass. Python type checking,
EditorConfig checks and `git diff --check` pass for the changed files.

No HIP SDK or GPU is present here. Rebuild both candidate directories, run the
existing two GPU packet fixtures and integrated model fixture, then use
`python3 scripts/moe-measure/stream-ab.py --profile`. The runner now verifies
scratch on every announced **execution** device, including mixed local/redirected
groups, rather than assuming cache ownership equals execution placement. Missing
declarations retain the previous strict per-owner check; working-tensor fallback
and zero-acceptance gates remain. Check that `ROCm1 prefill execution = ROCm0` is
announced on this machine and inspect the model fixture's `redirected` count.
Measure uninstrumented speed first, then transfer time, staging/compute memory and
DFlash acceptance. This revision has not been merged to `codex-compat`.

## PCIe path correction after the 120144 handoff

The `20261030-120144-995261` hardware run used `4a73011e7` but announced local
prefill on both GPUs. Its results do not validate redirected execution. The
separate latency-demand window did work: warm small-batch expert H2D was 0.2901
GiB, versus 13.3917 GiB in the previous candidate run. Total warm expert H2D was
63.0767 GiB and expert D2D was zero. The uninstrumented warm prefill changed from
439.21 to 457.53 tokens/s; completion hashes and speculative work differ, so this
is not an equal-work decode comparison or a redirection speedup.

The old link reader examined only the GPU endpoint. That misses an upstream
chipset/switch restriction when the endpoint itself has a wider link. The reader
now follows the resolved sysfs hierarchy and uses its narrowest link estimate.
A synthetic sysfs fixture reproduces identical x16 GPU endpoints with an x4
upstream connection on one path, verifies the resulting redirect decision, and
covers a slower intermediate bridge, idle speed, non-C numeric locales, malformed
PCI IDs and missing/invalid parent attributes. No card names, PCI addresses or
forced placement rules are added to runtime dispatch.

The handoff does not contain the host's sysfs attributes. It therefore cannot
establish whether this endpoint-only blind spot, unreadable attributes or another
topology estimate caused the inactive placement on that host. The startup link
lines now make that distinction inspectable. The A/B runner requires known link
data and placement declarations for multi-GPU cache runs and prints the actual
owner-to-execution map. Unknown topology still falls back locally in the runtime;
only the controlled multi-GPU benchmark rejects it instead of silently accepting
an unverified placement experiment.

Continue with the existing 5121-token / 128-token A/B fixture. For the reported
x16/x4 configuration, verify `ROCm1 prefill execution = ROCm0` and the corresponding
`Candidate-Prefill` map. Small decode/verify placement, KV/attention ownership,
resident budgets, packet arithmetic and cache admission are unchanged. No longer
context benchmark or new runtime control is introduced in this correction.

Validation: CPU Release build with measurement enabled; all three targeted CTest
entries pass (policy/topology, model prefill/checkpoint/reset, streamed packets).
The CPU model logits remain exact (NMSE 0); the 27 packet cases retain a worst
NMSE of 7.18e-15 and maximum absolute error of 3.06e-5. All twelve measurement-runner
Python tests, targeted Python type checks, EditorConfig, model-naming checks and
`git diff --check` pass.

HIP compilation, the redirected GPU model fixture, output/acceptance consistency,
activation-transfer overhead, new VRAM peaks and actual throughput remain to be
checked on gfx1100/gfx1101; the implementation environment has no HIP SDK or GPU.

## Combined decode/verify and upload pipeline package

This package starts from `21ddbbac` and keeps its placement and demand policy.
The supplied `20261030-130143-635571` archive finally announces ROCm0 prefill for
both owners. Its uninstrumented warm prefill is 549.19 versus 444.65 tokens/s;
the decode comparison has different completion hashes and speculative work.
In `02-measure/warm`, all 2490 routing histograms, completion hashes and DFlash
counts match. There, prefill is 549.70 versus 466.56 tokens/s and generation is
38.10 versus 37.28 tokens/s. Measurement-build timings are not uninstrumented
throughput results.

That measured warm candidate has 2197 all-hit small requests out of 2255, with
89.19 ms of CPU routing wait and 7.13 ms of host planning. Deleting those times
alone cannot explain a large multiple of its 3.33-second generation time. Larger
benefits would have to come from less graph fragmentation or better verify work
reuse and must be measured. The profiler's simultaneous device-allocation peak
falls by 471.71 MiB on that older revision, while resident cache sizes stay fixed.
The cold baseline is substantially slower than its next same-binary run, so the
large cold headline delta is not credited as an implementation speedup.

### Device slot lookup and asynchronous admission

For supported streaming groups with one to eight queries and at most 256 selected
IDs, `MOE_CACHE_LOOKUP` replaces the host map-copy boundary. The layer's I32 slot
map resides on its owning GPU. A wave32 block gathers physical slots and publishes
the logical IDs and a miss bit into a small coherent mapped notification.

An all-hit lookup continues without a CPU routing readback or admission decision.
A worker later observes demand using the same window policy. A delayed hit can
update demand but cannot revive a slot already evicted by a later request. A miss
waits on an HSA signal while the worker pins existing hits, admits the missing
experts directly into their final banks and uploads the group's complete mapping,
including invalidations of evicted experts in other layers. The upload stream
releases the signal after those copies; the GPU then re-gathers the slots.
There is no GPU spin kernel and no CPU stream synchronization inside admission.
The next layer cannot publish a miss before the preceding layer's readers finish.

The wait is an explicit HIP BatchMemOp graph node during capture. A plain
`hipStreamWaitValue64` call is not automatically captured. Its parameter arrays,
signals and notifications outlive all graphs; destruction clears those graphs
before releasing them. The implementation requires HIP 6.4 or newer, checks the
device stream-wait capability and probes an already-signaled graph wait at
initialization. Unavailable support retains host routing. Context synchronization,
batch/clock changes, graph recovery and destruction drain observers before reuse.
Each enabled GPU has one worker, asleep outside small-batch execution. This is
cache metadata, not another weight cache or a speculative expert predictor.

### Bounded transfer/compute overlap

Each prefill execution GPU now alternates two 32-expert staging lanes instead of
one. A separate nonblocking upload stream waits for a lane's consumed event,
uploads weights and descriptors, and records its ready event. MMQ/MMB wait for
ready, clear the same quantized read guard, compute, and record consumed. Empty
packets are handled too. The next lane can upload while the current packet runs;
reuse across layers and gate/up/down banks remains bounded and event ordered.

Uploads use the existing backend's malloc-stage pool and mutex, including its
mmap workaround and optional tensor filter. There is no second host-stage pool.
On the supplied placement, another lane adds approximately 29.01 MiB on ROCm0,
plus less than 0.1 MiB of device maps across both GPUs; the resident banks remain
unchanged. This is an allocation-size estimate, not a new measured peak saving.
ROCm1 needs no large-packet staging when all its prefill groups redirect to ROCm0.
Large-batch routing still reads back IDs once per layer. Transfers of the next
layer's experts cannot precede knowledge of its router result.

### Verify dispatch after hardware profiling

The grouped RDNA3 verify candidate from d9c17ce was numerically correct after the fractional-scale correction, but slower on both physical GPUs. It has been removed together with its dispatch override. Five to eight query operations again use the existing per-type MMVQ/MMQ/MMB selection. In particular, IQ4_NL/IQ4_XS retain native MMVQ through six queries, while IQ2_S/IQ3_S/IQ3_XXS retain their four-query limit. The GPU slot lookup, bounded upload pipeline and corrected shared dot products remain in use. No inactive candidate or runtime switch is retained.

The normal draft width stays unchanged. `decode-ab.py` runs the existing A/B
fixture at draft maxima 3, 5 and 7, corresponding to target verify widths up to
4, 6 and 8. Each width is applied equally to baseline and candidate; all other
Fish/JSON settings stay unchanged. No application flag or environment switch is
introduced. The existing main-model mixed quantization remains native.

### Validation and the next hardware round

The GPU packet fixture also uses both lanes, poisons every reused lane, and checks
the final partial guard. Twenty added real-shape verify cases compare the ordinary
verify dispatch against streamed MMQ/MMB on exactly Q8/BF16-representable activations.
A separate two-layer fixture runs the same lookup graph twelve times without an
evaluation callback, exercising cold admission, all-hit continuation, eviction,
duplicate/unsorted IDs and graph capture/replay against a dequantized CPU oracle.
Unsupported signal graphs print a skip; they do not pass as device-lookup proof.
The integrated model fixture adds widths five and seven to its existing prefill,
checkpoint and sequence-reset comparisons. CPU policy tests cover a delayed
hit observation after eviction without changing residency.

New HIP kernels, graph waits, event ordering, production logits/DFlash acceptance,
Vision/save/restore/rollback compatibility, end-to-end gains and peak VRAM are
still GPU tests to be run on the two physical cards. Existing attention, KV,
prompt-tail ingest, SSD cache and Vulkan construction are unchanged. CPU model
equality does not validate the new device kernels.

Keep the baseline binaries. Rebuild both candidate build directories and the two
test targets with the normal ROCm configuration, then run:

```sh
./build-rocm-moe-stream-reference/bin/test-moe-stream --backend ROCm0
./build-rocm-moe-stream-reference/bin/test-moe-stream --backend ROCm1
./build-rocm-moe-stream-reference/bin/test-llama-archs --test-moe-cache-prefill -s 42
python3 scripts/moe-measure/decode-ab.py --profile
```

The suite forwards the existing A/B runner options, writes one handoff for all
widths, and preserves partial results on failure. It requires device routing and
the transfer pipeline on all cache GPUs, retains placement/working-copy and
zero-acceptance gates, and stops at the first failing width. Runtime fallback
remains safe; this controlled test rejects it instead of calling it a successful
three-part benchmark. `--draft-widths 3` can run the existing width alone.
Host reports now separate device all-hit layers, worker planning time and legacy
CPU routing wait. A zero CPU routing wait does not mean a zero-duration GPU signal
wait or zero observer cost. Inspect profiler kernel/transfer overlap and actual
allocation lifetimes separately from host enqueue measurements.

Implementation checks: CPU Release with measurement enabled passes the three
targeted CTest entries. The CPU model logits remain exact (NMSE 0); the 27 packet
cases have worst NMSE 7.18e-15 and maximum absolute difference 3.06e-5. Release
without measurement also builds `llama` and the RPC backend; RPC's operation-count
protocol patch is bumped to 8.0.3, and both process-local operations stay rejected.
All 18 measurement/runner tests, targeted Python type checks, EditorConfig and
`git diff --check` pass. These results do not execute device lookup or the new
verify kernel; the dedicated GPU fixtures are provided for the local hardware run.

The final Release HIP build succeeds for both `gfx1100;gfx1101`, including
`ggml-hip`, `llama-server`, `test-moe-stream` and `test-llama-archs`. Compilation
uses the official ROCm 10.3.0a20261030 SDK (Clang 24), not the production machine's
ROCm 10.1. That SDK warns about the context-query API's deprecation; it remains
available for the HIP 6.4-compatible BatchMemOp setup. No physical GPU is exposed
in this environment, so the new GPU fixtures are compiled but not executed.

## IQ2_S / IQ3_XXS fractional-scale correction after d9c17ce

The first physical gfx1100 run passes all 27 previous packet cases with NMSE 0.
The new five-query IQ2_S case then aborts at NMSE 2.75919393e-10, above the
unchanged 1e-10 limit. IQ3_XXS also has a larger discrepancy than the other formats
(about 1.04e-11). ROCm1 was interrupted before completion, and the later device
lookup and integrated model checks are not validated by that partial run.

The shared native MMVQ helpers, also used by ordinary decode, truncate fractional
scales in integer arithmetic. IQ2_S computes
`(s0*l0 + s1*l1 + (s0+s1)/2)/4` as integers. Its dequantization instead requires
`(s0*(2*l0+1) + s1*(2*l1+1))/8`. IQ3_XXS similarly needs `(2*l+1)*s/4`
rather than integer-truncated `(l*s + s/2)/2`. The MMQ path retains these fractions.
The correction keeps the scaled numerator integral and applies 1/8 or 1/4 in
FP32 after conversion. Dot-product sums and scale factors fit the existing signed
24-bit multiply operands and 32-bit accumulator. No test tolerance is widened.

A CPU reproduction uses the fixture's seed 47, K=2560, M=640, five queries and the
same selected experts and exactly representable Q8 activations. It emulates each
old/corrected native dot and wave32 reduction and compares against CPU-dequantized
weights with double-precision accumulation:

| Format | Old helper NMSE | Corrected helper NMSE |
| --- | ---: | ---: |
| IQ2_S | 2.75835298e-10 | 5.46604166e-15 |
| IQ3_XXS | 1.03850740e-11 | 5.44969173e-15 |

These are CPU emulation results, not new GPU measurements. The small difference
from the reported GPU pairwise error also includes MMQ's FP32 accumulation order.
The correction affects both existing decode and grouped verify for these two
formats, so their numerical output can change slightly from the old baseline.
Router selection, cache policy, attention arithmetic and runtime settings are
unchanged. Production logits and DFlash acceptance still need hardware validation.

The twenty small-verify GPU cases now also run each query separately through the
ordinary one-token operation. They compare grouped verify, streamed MMQ and
single-token decode independently with a CPU dequantization/double-accumulation
oracle, and compare decode with verify. All NMSE limits remain 1e-10. Diagnostic
values are flushed before asserting so redirected failure logs retain them.

Local validation: the Release CPU `test-moe-stream` CTest passes all 27 packet cases and the padding guard check (22.55 s). The HIP Release build compiles and links `llama-server`, `test-moe-stream` and `test-llama-archs` for gfx1100 and gfx1101 with ROCm 10.3.0a20261030 (Clang 24). No physical GPU is available here; the corrected GPU arithmetic, device lookup, integrated model behavior and performance remain to be checked with the production ROCm 10.1 setup.

Rebuild both candidate directories after pulling this correction. In Fish, this
block captures stdout and stderr from all three tests and stops after a failure:

```fish
begin
    ./build-rocm-moe-stream-reference/bin/test-moe-stream --backend ROCm0
    and ./build-rocm-moe-stream-reference/bin/test-moe-stream --backend ROCm1
    and ./build-rocm-moe-stream-reference/bin/test-llama-archs --test-moe-cache-prefill -s 42
end > test.log 2>&1
```

Run the performance suite only after the correctness tests complete successfully.

## Physical GPU results after f2efb69 and verify rollback

The supplied `moe-decode-ab-20261030-202448-724033-handoff.tar.gz` completes all draft widths. `test(2).log` validates 47 packet cases per GPU, including twenty verify cases with independent CPU and one-token references. Worst pairwise NMSE is 5.86442089e-14; the worst CPU-oracle NMSE is 5.35913598e-14. The device-lookup fixture passes on both gfx1100 and gfx1101 with NMSE 2.5884e-15, including twelve graph executions and cross-layer eviction. The integrated model fixture passes checkpoint/reset and cache-budget fallback comparisons with worst logit NMSE 5.00462e-13. Its summaries report zero redirected operations, so it is not proof of the remote-owner prefill path in the production model.

The uninstrumented warm measurements show that faster prefill is being offset by a verify regression:

| Draft maximum | Baseline prefill t/s | Candidate prefill t/s | Baseline decode t/s | Candidate decode t/s |
| --- | ---: | ---: | ---: | ---: |
| 3 | 455.70 | 544.07 | 33.72 | 32.41 |
| 5 | 474.22 | 580.39 | 34.83 | 21.69 |
| 7 | 479.51 | 594.46 | 28.70 | 18.07 |

The draft-7 profiler records an average IQ4_NL MMQ kernel duration of 173.69 us on gfx1100 and 187.61 us on gfx1101 in the baseline. The new grouped verify kernel averages 929.53 us and 1406.87 us respectively. These are per-call averages from the mixed cold/warm runs, not a fixed-routing microbenchmark. The new verify kernels sum to 4.79 GPU-seconds at draft 5 and 6.04 GPU-seconds at draft 7 across both GPUs. Summed GPU durations can overlap and must not be subtracted directly from request time.

The code repeats leader/deduplication scans for each four-row block and serializes matching query dots while staging weights in LDS. This is a plausible source of the measured cost; the traces establish the regression, not a breakdown of LDS stalls versus instruction cost. Removing the candidate restores the previous dispatch exactly, including the native kernels it had also overridden for already-supported types.

All completion hashes differ between baseline and candidate in this suite. Draft-5 warm acceptance falls from 86/197 to 76/251, while draft-7 warm acceptance rises from 85/287 to 89/260 despite slower decode. The kernel regression therefore cannot be attributed to lower acceptance alone. The request uses temperature 0.7 and seed 42; the changed generation trajectories do not establish production-logit equivalence. The synthetic numerical tests passing does not close that production validation requirement.

GPU-side cache resolution is active and its device waits are still measurable. A zero host routing wait in the report does not mean zero GPU waiting. Those waits and cache demand should be assessed again after removing the verify regression, before changing the admission policy or synchronization design. The existing prefill placement and both staging lanes are preserved.

For the next hardware comparison, retain the baseline binaries and rebuild only the candidate directories. Run the same numerical tests first, then `python3 scripts/moe-measure/decode-ab.py --draft-widths 5 --profile`. This focuses the next comparison on the clearest regression. No speedup after the rollback has been measured yet.

Local rollback validation: the CPU Release targets `test-moe-stream` and `test-llama-archs` build successfully. The three targeted CTest entries `test-moe-stream`, `test-moe-cache-policy` and `test-moe-cache-prefill` pass (22.47 s total); the GPU cases skip without hardware. Source comparison confirms that MMVQ and the `MUL_MAT_ID` dispatcher exactly match their pre-candidate implementations, while the f2efb69 numerical correction and regression tests remain unchanged. A HIP compiler is unavailable in the current workspace, so neither a fresh HIP build nor physical GPU execution of this rollback is claimed.

## Completion differences: diagnostic before further decode changes

The draft-3 handoff `moe-decode-ab-20261030-233708-744468` contains three distinct completion hashes within the baseline's six requests, and three within the candidate's six requests. Recomputing the hashes from the archived responses confirms the implementation: they cover message/text/finish reason, including reasoning, and exclude response IDs and timings. The differences are real generated text. Both builds vary between requests; the baseline already does so without the new cache execution.

The request uses temperature 0.7 and seed 42, while the Fish template also enables dynamic temperature. A fixed seed does not establish identical rendered prompt tokens or bitwise-identical target probabilities. The candidate additionally contains the intentional IQ2_S/IQ3_XXS fractional-scale correction that the old baseline lacks. These are relevant differences, not a proven explanation of the first changed token. Existing synthetic model coverage uses Q8_0 experts and does not establish mixed-IQ production-model equivalence.

Keep draft maximum 3 while investigating this. The focused diagnostic uses the existing uninstrumented baseline and candidate binaries, the same positive MoE cache budgets and the reference Fish template:

```sh
git pull --ff-only
python3 scripts/moe-measure/completion_diagnose.py
```

No CMake rebuild or packet test is needed for this Python-only addition. Stop an existing server on port 8080 before running it. The original Fish template and request are not edited. Generated diagnostic launchers set the existing draft maximum to 3; sampling changes are confined to the diagnostic HTTP requests. There are no new application flags or environment variables.

The script renders and tokenizes the original chat request on each build, checks that the prompt is identical, then sends explicit token IDs to the native completion endpoint. Each build generates twice with plain greedy sampling: temperature 0, dynamic range 0 and only the temperature sampler. Raw output token IDs and the pre-sampling top-32 log probabilities are saved. This removes the chat response parser from the token comparison and checks repeatability within each build as well as differences across builds. Library hashes, executable hashes and server properties are recorded too.

It then starts fresh servers and replays the same baseline token prefixes on both builds. Probes cover the prompt boundary and the earliest observed token divergence; if greedy outputs match, the second probe is at position 32 or the last available token. Each probe predicts one token and verifies that no speculative drafts were generated, separating a fixed-prefix target check from free-running verify behavior. Probabilities from generated sequences are compared only through the first differing token, while the preceding token prefix is still identical.

The result is `report.json` plus one handoff archive. A complete diagnostic means data collection succeeded, not that model equivalence passed. Top-32 log-probability differences and top-1 margins are evidence for investigation; they are neither full-vocabulary logit NMSE nor a quality verdict. These runs force CPU probability collection and different sampling controls, so their durations are not performance measurements. Real-model GPU execution remains a hardware task; there are no further decode optimizations in this diagnostic change.

Local checks: nine focused Python tests pass, covering greedy controls, unchanged cache budgets, generated-token/probability alignment, prompt mismatch rejection, fixed baseline prefix replay, comparison stopping at the first different token, and partial handoff preservation. Targeted `ty`, EditorConfig and `git diff --check` pass. The native HTTP/model execution has not been run here because the production models and GPUs are unavailable.

## Greedy diagnostic results and single-token control

The supplied `moe-completion-diagnose-20261031-001111-941090` handoff verifies the same rendered prompt and 5121 prompt token IDs on builds 82478ef and 579880d. Every returned token is an argmax of its reported raw probabilities with temperature 0, dynamic temperature 0, mirostat 0 and only the temperature sampler. The baseline's two generations first differ at zero-based position 125; the candidate's first differ at position 7. Candidate repeat 1 has exactly the same 128 output token IDs as baseline repeat 0.

The early candidate divergence follows the shared text `The user has provided 40`. Repeat 0 ranks ` identical` at 44.67% and ` cases` at 42.88%; repeat 1 ranks ` cases` at 44.34% and ` identical` at 41.61%. The old baseline also reverses two close leading choices at its position 125. These are actual token changes with the same preceding tokens, not response-format or random-sampling differences. Close margins explain how a probability change becomes a different completion; they do not explain the probability change itself.

Raw probability rows already differ at the first token after prefill, including within each build. Both fresh, fixed-prefix replay probes generate the same next token across builds and report no draft tokens, but their top-32 log probabilities differ. At prefix 7 the baseline's replay chooses ` identical`, whereas both of its free-running generations choose ` cases` at that same prefix. Replay recomputes the prefix in prefill and changes the final prompt batch from 1 to 8 tokens; free-running generation uses incremental decode/verify state. This localizes a comparison to execution path or state differences, without identifying the responsible operator or proving a rollback defect. The summary's maximum shared log-probability delta is not a full-vocabulary logit error and can come from low-probability candidates.

The next control reuses the same binaries, prompt and cache budgets but sets the existing server draft maximum to 0:

```sh
git pull --ff-only
python3 scripts/moe-measure/completion_diagnose.py --draft-max 0
```

No build, packet test or profiler is needed. The original launcher remains unchanged. The draft model and its target-feature capture remain configured; this is a control without draft tokens and speculative target verify batches, not a test that removes all DFlash infrastructure. Draft projection/ingestion can still run, so its timings are not a non-speculative performance benchmark. The diagnostic rejects any response reporting nonzero draft tokens, including the repeated generations, and archives incomplete results on failure.

Within-build repeatability in this control distinguishes variation that persists without speculative verify from variation that needs the speculative execution path. It does not alone prove the cache correct. Cross-build differences still include the IQ2_S/IQ3_XXS fractional-scale correction absent from the old baseline, changed prefill placement and different matrix-multiply paths. No kernel, attention arithmetic or cache-policy change is made based on the greedy handoff. Physical execution of the zero-draft control remains open; eleven focused Python tests cover collection, validation and failure handling locally.

## Zero-draft results and real-score TopK isolation

The supplied `moe-completion-diagnose-20261031-002803-346227` handoff completes draft maximum 0 with identical prompt and binary/library provenance to the preceding draft-3 diagnostic. Both repeats within each build produce the same 128 token IDs. Their raw probabilities still differ, including at the first post-prefill token. Removing speculative verify therefore did not eliminate numerical variation; two equal completions are not proof of reproducible logits.

The first cross-build token difference moves to position 125 (zero-based), after 125 identical generated tokens. Baseline repeats choose ` single` at 38.76% and 37.40%; candidate repeats choose ` substantive` at 38.12% and 39.06%. Fixed-prefix prefill replay at 125 chooses ` single` in both builds (37.26% and 38.04%). The candidate still has a prefill/incremental-path difference without speculative verify. This does not identify its cause, and the old baseline's missing fractional-scale correction remains a cross-build confounder.

One concrete shared candidate is ordinary HIP `TOP_K`, before `QSA_SELECT`: `common.cuh` excludes HIP from `GGML_CUDA_USE_CUB`, and `top-k.cu` uses radix selection above the default 1024-column bitonic threshold. At the cutoff, `atomicAdd(equal_count)` admits the first arriving tied cells. The kernel permits different index sets with the same selected score values, which existing backend tests intentionally accept. For QSA, different finite-score pools can contain different K/V values, so valid but changing tied selections can affect attention. Pool padding adds an unused block; the current 5121-token, four-cell-pool prompt reaches this radix path. Neither the presence of finite cutoff ties in the production scores nor their responsibility for the observed logits has yet been measured. Reordering the same pool set or changing choices only among `-inf` pools cannot explain a QSA mask change.

The new `test-qsa-topk-trace` executable uses the existing model/cache/backend arguments and exact prompt token IDs from the zero-draft diagnostic. It runs two prefills in one process with fresh model memory and retained expert-cache state. It collects only named QSA TopK nodes through the existing evaluation callback, validates index bounds, uniqueness and ranking, and records per-row SHA-256 fingerprints of scores and canonical visible pool sets. The second pass distinguishes changed score inputs from changed visible sets with matching score fingerprints. It makes no speculative drafts or decode calls. The configured draft model and target-feature capture are initialized; draft ingestion/projection and server scheduling are not reproduced.

For the first batch with a finite ambiguous cutoff on each observed device, it also copies the entire score matrix unchanged to an independent tensor on that same device and repeats ordinary TopK eight times. It compares visible sets against the original operation and between replays, then byte-compares the frozen input against its original copy. Each input is bounded to 32 MiB; prompt length is bounded to 8192 and rows to 1024. Only small fingerprints and summary counters are retained across calls, and tensor values are not dumped to the log.

Run this focused diagnostic on the existing configured HIP build; a separate server must be stopped first:

```fish
git pull --ff-only
and begin
    set -lx ROCM_PATH $HOME/opt/rocm-10.1
    set -lx HIP_PATH $ROCM_PATH
    set -lx LD_LIBRARY_PATH $ROCM_PATH/lib $LD_LIBRARY_PATH
    cmake -S . -B build-rocm-moe-stream-reference
    and cmake --build build-rocm-moe-stream-reference --target test-qsa-topk-trace -j28
    and python3 scripts/moe-measure/qsa_topk_diagnose.py --source-run results/moe-completion-diagnose-20261031-002803-346227
end
```

The Python wrapper preserves the original Fish file and cache budgets. It prints a short summary and creates a handoff containing `events.json`, `report.json`, the generated launcher, prompt IDs and the native log. Nonzero exit, missing coverage, no ROCm coverage or incomplete frozen-input replay is a diagnostic failure. Partial logs are archived on failure. No additional benchmark or `test-moe-stream` run is requested.

Interpretation: `matching_score_hash_changed_visible_set_rows > 0` or changed sets on byte-verified frozen inputs demonstrate selection variability for the captured scores. Finite ambiguous cutoffs without observed changed sets show a possibility, not causation. No finite cutoff ambiguity would reject this candidate for the captured inputs. Changed score rows already have an upstream difference that TopK did not create. The evaluation callback introduces synchronization and can prevent cross-node fusion; absence of drift under this instrumentation does not exclude a race or other uninstrumented execution-path issue. These are numerical diagnostics, not performance measurements, and do not establish production logits or DFlash acceptance equivalence.

Local validation: CPU Release build and the focused CTest pass. Native self-tests cover finite and masked ties, signed zero, output-order independence, invalid selections, eight CPU frozen-input executions, and the distinction between changed inputs and changed selections. Six Python tests cover exact prompt/budget reuse, provenance checks, trace completeness, absence of ROCm coverage, frozen-input validation, timeout cleanup restricted to the owned process group and partial handoff preservation. Targeted type/style checks pass. Physical gfx1100/gfx1101 model execution and the TopK hypothesis remain open. No production backend, kernel, attention arithmetic or cache policy is changed.

### Model-resolution startup fix

The supplied `qsa-topk-diagnose-20261031-010355-855240` handoff stops before model loading: the native target path is empty. `common_params_parse(..., LLAMA_EXAMPLE_SERVER)` deliberately defers HF/model resolution to the caller, and the standalone diagnostic omitted that step. The tool now calls the same `common_models_handler_init/apply` pair used by the server, resolving both the target and explicit draft reference through the existing cache/download mechanism before initializing their contexts. Empty resolved paths are rejected explicitly. This changes diagnostic startup only; no QSA measurement was obtained from the failed run.

The wrapper also includes the native diagnostic error in its failure summary when available, preserving the full log and partial handoff. Rebuild only `test-qsa-topk-trace` and rerun the same Python command; CMake reconfiguration, server rebuild and a new completion diagnostic are unnecessary.

Validation: the CPU Release target builds; the focused `test-qsa-topk-trace` and existing `test-model-resolution` CTests pass. A native offline startup smoke test with an isolated synthetic HF cache reaches the intentionally invalid target GGUF file after resolving model references, rather than failing with an empty model path. It performs no inference or downloads. Six Python tests, targeted type/style checks and `git diff --check` pass. Real-model HIP execution remains open.

### Large-batch lookup service deadlock

The supplied `qsa-topk-diagnose-20261031-011039-171481` reaches all twelve QSA layers of the first 1024-token batch, then times out. Both GPUs report enabled device routing. The twelve captured operations have 320 columns and k=320; none has a finite ambiguous cutoff or starts a frozen replay. They do not test the later radix-selection hypothesis. The reported prolonged GPU load is consistent with a device wait, not evidence of slow TopK sorting.

Source inspection identifies a liveness bug at the next stage. The diagnostic requests one output per 1024-token batch. Qwen4exp crops its last-layer FFN to that output row, so this operation qualifies for device cache lookup even though its parent ubatch has 1024 tokens. `begin_compute()` previously started admission workers only when the parent batch had at most eight tokens. A cold last-layer lookup therefore publishes a miss and waits for a ready signal, while its servicing worker stays parked. This also affects other callers producing such mixed large/small graphs; it is not a TopK arithmetic defect. Confirmation that this explains the physical hang requires the next GPU run.

`begin_compute()` now receives the executing graph. The existing at-most-eight-token fast path is retained; larger graphs also activate the existing services when they contain `MOE_CACHE_LOOKUP`. Large graphs without that operation keep the workers parked. No graph topology, kernel, weight-transfer mechanism, cache admission rule or numerical computation is changed. The synthetic MoE model test now starts with a cold 64-token prefill requesting one output, checks its logits against the uncached model and records cropped device-lookup coverage. When last-layer device lookup is available, later decode lookup coverage also requires that the cropped prefill path was covered. CPU execution validates the model/cropping comparison but cannot validate the HIP service handshake.

The diagnostic's overall wait is reduced from 900 to 180 seconds. On timeout it now preserves complete TopK records in `events.json` and records the last captured event in `report.json`, skipping an unfinished final log line. Process-group cleanup remains restricted to its own child. This timeout bounds a failed diagnostic; it is not a kernel performance threshold.

Rebuild the existing `test-qsa-topk-trace` target and rerun the same `qsa_topk_diagnose.py` command. Its library dependency rebuild includes the cache-service fix. A full backend test suite or A/B performance run is not needed for this next physical check. The original completion drift and DFlash acceptance comparison remain unresolved; fixing this deadlock does not establish numerical equivalence.

Local validation: both CPU Release targets build. The focused `test-moe-cache-prefill` and `test-qsa-topk-trace` CTests pass (1.58 seconds total). The model fixture reports worst logit NMSE 0 with checkpoint/reset checks passing; its device/cropped lookup counters are both zero because HIP execution is skipped. Seven Python tests pass, including retention of partial events after timeout and a truncated final log record. Parsing the actual failed GPU log recovers twelve records on ROCm0/ROCm1 at position 0, ending at layer 47, with no frozen replay. Targeted type/style checks and `git diff --check` pass. A fresh HIP build, the GPU cropped-lookup regression and a completed physical-model trace remain open.

### Physical TopK result and deterministic cutoff selection

The supplied `qsa-topk-diagnose-20261031-093107-400368` completes in about 51 seconds on gfx1100/gfx1101. Both prefills reach all 72 QSA TopK calls with identical score fingerprints and visible pool sets. The prior large-batch lookup hang is no longer reproduced. The ten finite ambiguous rows reported across both passes are five distinct row occurrences per pass, at prompt position 3072 with 1088 columns and k=512: one each at layers 11 and 15 on ROCm0, and two at layer 31 plus one at layer 35 on ROCm1. Each cutoff has two equal scores competing for one remaining place.

Frozen-input replay does change selections on both devices. At layer 11 on ROCm0, one row changes between repeats 0 and 1. At layer 31 on ROCm1, up to two rows change between consecutive repeats. Every replay byte-checks its unchanged source matrix; ranking, index bounds and uniqueness pass. This establishes ordinary HIP radix TopK selection variability for actual finite QSA scores. It does not establish that this is the only cause of the earlier completion/probability differences. The two instrumented prefills did not drift, and this run contains no decode, verify or acceptance measurement.

The custom CUDA/HIP radix gather now resolves identical cutoff keys by ascending source-column index. Histogram workgroups cover contiguous column ranges. The last histogram already counts exact cutoff keys per range; these counts provide each workgroup's starting tie rank. Within a workgroup, the existing physical-wave prefix-sum helper and a small shared wave-count array assign each tie its deterministic rank. The first remaining k ranks are retained. Columns above the cutoff retain their existing unordered atomic gather, so output order remains unspecified, while the selected set is stable. QSA_SELECT sorts that set before attention, and TOP_K_MASK is independent of its ordering. This does not assume anything about KV-cell order or change unequal-score ranking, score arithmetic, pool expansion, attention or cache state. Signed-zero key ordering is retained.

No device allocation or kernel launch is added; the previous global tie counter is removed. Workgroup barriers for tie compaction are internal to the existing gather kernel, with no host synchronization. Existing dispatch thresholds, bitonic and NVIDIA CUB paths, CPU, Vulkan and application controls are unchanged. This is a correctness fix, not a demonstrated throughput improvement. Its HIP build, physical cutoff tests, real-score replay, uninstrumented repeatability and performance still require hardware validation; the local CPU build cannot compile or execute the changed GPU kernel.

The existing trace executable also provides a model-free ROCm cutoff regression. Four shapes cover the observed 1088-column prefill, unaligned tails, one-row selection and a 65537-column range spanning the 64-workgroup cap. Inputs include zero ties, masked ties, two finite cutoff ties, distinct positive/negative scores, many finite ties and fewer visible cells than k. Eight executions per shape must preserve ranking, uniqueness, input bytes and the exact independently sorted lower-index cutoff set. The default CPU self-test validates these fixtures, ranking and replay stability but explicitly skips the HIP-specific lower-index requirement. Two matching tie cases are added to test-backend-ops; its cross-backend check retains the ordinary unordered/tied-score contract.

On the existing configured HIP build, stop any running model server and run:

```fish
git pull --ff-only
and cmake --build build-rocm-moe-stream-reference --target llama-server test-qsa-topk-trace -j28
and ./build-rocm-moe-stream-reference/bin/test-qsa-topk-trace --backend ROCm0
and ./build-rocm-moe-stream-reference/bin/test-qsa-topk-trace --backend ROCm1
and python3 scripts/moe-measure/qsa_topk_diagnose.py --source-run results/moe-completion-diagnose-20261031-002803-346227
```

The finite-ambiguity count need not become zero; equal scores remain equal. Both frozen change counters should be zero. After that check, `python3 scripts/moe-measure/completion_diagnose.py --draft-max 0` tests uninstrumented target repeatability, before repeating with draft maximum 3. The old baseline still lacks the intentional IQ2_S/IQ3_XXS fractional-scale correction and this cutoff fix, so cross-build differences alone cannot establish a MoE-cache regression. No additional performance optimization is bundled with this correction.

Local validation: CPU Release builds of test-qsa-topk-trace and test-backend-ops pass. The focused trace CTest passes in 0.54 seconds, including all four synthetic shape fixtures and their eight CPU replays. The two added backend-op cases pass on CPU. EditorConfig and git diff --check pass. There is no HIP/CUDA SDK or physical GPU here: the modified device kernel is neither compiled nor executed locally. The existing Python wrapper is unchanged, and no model generation or performance suite is run locally.

## 2026-11-01: corrected reference for the next comparison

The supplied physical gfx1100/gfx1101 cutoff regressions pass all four shapes and eight repetitions per shape on each GPU. The real-score trace `qsa-topk-diagnose-20261031-095514-825318` completes both 72-call prefills with unchanged scores and visible sets; all sixteen frozen executions now retain the original selection. The ten finite ambiguous rows still exist, as expected. This validates the cutoff correction for the captured cases, not every model input or its performance.

The two subsequent completion handoffs (`095808-995396`, draft maximum 0, and `100407-664427`, maximum 3) use identical binaries and the same 5121 prompt token IDs. Within the candidate, both repetitions have exactly equal 128 output token IDs and all reported top-32 probability rows. Draft 0 and draft 3 also choose the same 128 tokens. Both draft-3 candidate requests accept 87/118 draft tokens (73.73%), with forty DFlash rounds and mean output length 3.17. The historical baseline still varies between repetitions.

Decode and speculative verify are not established as numerically equivalent: 127 candidate probability rows differ between draft settings. The largest selected-token log-probability difference is 0.12464; the largest shared top-32 difference, 1.42216, concerns a very low-probability candidate. These are reported probabilities, not full-vocabulary logit NMSE. Candidate prefix replays at 0 and 125 are identical across the two draft settings. A numerically aligned legacy execution reference is needed before attributing remaining differences to the MoE changes.

### Reference scope

Reference branch: [diagnostics/moe-reference-correctness](https://github.com/inf9144/llama.cpp/tree/diagnostics/moe-reference-correctness), pinned commit `55ee91f6a6e63c1a47de748e2d20cbc0d6db7c34`, directly on `82478efb935b4e6a99946132553435d6f55fe8cb`.

Only two production files change: the fractional IQ2_S/IQ3_XXS scale correction in `vecdotq.cuh` and the deterministic radix cutoff in `top-k.cu`. Both complete files are byte-identical to the tested candidate at `45d51cb`. The existing `test-qsa-topk-trace.cpp` is copied unchanged and registered in CMake so that the same model-free cutoff regression can run against the reference's own libraries and headers. No MoE streaming operation, device lookup, window policy, cache placement, allocator or model/attention change is copied into the reference. Its original measurement hooks remain available and default-off.

The corrected binaries use new `build-rocm-moe-corrected-reference` and `build-rocm-moe-corrected-measure` directories. Historical build directories and Fish templates are not rewritten. The completion diagnostic accepts the same test-only `--baseline-reference` binary override already available in stream-ab.py. Default paths remain compatible with earlier runs. The A/B report no longer labels an arbitrary selected baseline as source commit 82478ef; executable hashes and startup logs remain the evidence for each selected build.

### Evening build and numerical controls

Run this from the root checkout on `feature/moe-cache-prefill`, with no model server occupying port 8080. The initial-cache script copies the matching candidate CMake compiler, architecture, compile/link flags, backend and llama options through CMake's cache reader. It omits package discovery, build/source paths and version metadata; it rejects embedded candidate build-directory paths and incompatible HIP/instrumentation settings. SDK discovery still uses the same ROCm 10.1 environment below. Existing candidate build caches must be present. The worktree check refuses a different revision or tracked edits instead of resetting an existing checkout.

```fish
begin
    set -lx ROCM_PATH $HOME/opt/rocm-10.1
    set -lx HIP_PATH $ROCM_PATH
    set -lx LD_LIBRARY_PATH $ROCM_PATH/lib $LD_LIBRARY_PATH

    git pull --ff-only
    and git fetch --no-tags origin diagnostics/moe-reference-correctness
    and begin
        if test -e ../llama-moe-reference-correctness
            test (git -C ../llama-moe-reference-correctness rev-parse HEAD) = 55ee91f6a6e63c1a47de748e2d20cbc0d6db7c34
            and git -C ../llama-moe-reference-correctness diff --quiet HEAD
        else
            git worktree add --detach ../llama-moe-reference-correctness 55ee91f6a6e63c1a47de748e2d20cbc0d6db7c34
        end
    end
    and python3 -m unittest discover -s scripts/moe-measure -p test_completion_diagnose.py
    and cmake -S ../llama-moe-reference-correctness -B build-rocm-moe-corrected-reference -G Ninja \
        -C scripts/moe-measure/reference-options.cmake -DLLAMA_BUILD_TESTS=ON
    and cmake --build build-rocm-moe-corrected-reference --target llama-server test-qsa-topk-trace ggml-hip -j28
    and ./build-rocm-moe-corrected-reference/bin/test-qsa-topk-trace --backend ROCm0
    and ./build-rocm-moe-corrected-reference/bin/test-qsa-topk-trace --backend ROCm1
    and python3 scripts/moe-measure/completion_diagnose.py --draft-max 0 \
        --baseline-reference build-rocm-moe-corrected-reference/bin/llama-server
    and python3 scripts/moe-measure/completion_diagnose.py --draft-max 3 \
        --baseline-reference build-rocm-moe-corrected-reference/bin/llama-server
end
```

This builds the corrected reference only and reuses the existing candidate executables. The source files affecting candidate execution are unchanged by this preparation. The Python tests use mocked HTTP/server calls and no GPU/model downloads. The two native checks load no model; each verifies four shapes with eight GPU repetitions. The two completion diagnostics then write separate handoff archives. A successful collection exit is not an equivalence verdict: return both archives to compare within-build stability, identical-prefix baseline/candidate probabilities and draft-0/draft-3 consistency before a performance run.

### Prepared profiler command after numerical review

The existing A/B suite already accepts separate baseline reference/measurement paths. After reviewing the numerical controls, build the corrected measurement binary with options from its matching candidate configuration, then profile only draft maximum 3:

```fish
begin
    set -lx ROCM_PATH $HOME/opt/rocm-10.1
    set -lx HIP_PATH $ROCM_PATH
    set -lx LD_LIBRARY_PATH $ROCM_PATH/lib $LD_LIBRARY_PATH
    cmake -S . -B build-rocm-moe-stream-measure -DLLAMA_MOE_MEASURE=ON
    and cmake --build build-rocm-moe-stream-measure --target llama-server ggml-hip -j28
    and cmake -S ../llama-moe-reference-correctness -B build-rocm-moe-corrected-measure -G Ninja \
        -C scripts/moe-measure/reference-options.cmake -DLLAMA_BUILD_TESTS=ON
    and cmake --build build-rocm-moe-corrected-measure --target llama-server ggml-hip -j28
    and python3 scripts/moe-measure/decode-ab.py --draft-widths 3 --profile \
        --baseline-reference build-rocm-moe-corrected-reference/bin/llama-server \
        --baseline-measure build-rocm-moe-corrected-measure/bin/llama-server
end
```

This performance step is separate from the initial controls. Keep existing model, cache budgets, prompt, batch and device settings unchanged. Throughput must be interpreted together with generated tokens and DFlash work; reference/candidate differences alone do not identify a waiting, transfer or kernel bottleneck.

Validation limits for this preparation: the execution environment is unavailable. No new Python/CMake execution, CPU/HIP build, type/style checker or physical GPU test has run here. Source inspection and repository comparisons verify the four-file reference scope, the two exact production-file matches and the unchanged copied test. Two unit cases are added for relative and absolute/space-containing baseline binary overrides. The native reference build, copied tests, CMake option transfer and new Python cases remain to be executed. The production branch is not merged.

## 2026-11-02: aligned correctness and first comparable throughput

Build instructions for this Ryzen 9 7950X setup use `-j28`. The earlier profiler recipe omitted rebuilding the candidate measurement binary; it is corrected above. The executable bit on `stream-ab.py`, lost during the previous tooling-only update, is restored.

### Numerical controls on gfx1100 and gfx1101

The corrected reference at `55ee91f` passes all four synthetic cutoff fixtures and eight repetitions per fixture on each GPU. Completion handoffs `moe-completion-diagnose-20261102-091419-294786` and `moe-completion-diagnose-20261102-091652-931861` compare that reference against the unchanged candidate executable at `45d51cb`. Both use the same 5121 prompt token IDs. At draft maximum 0 and 3, both repetitions and both builds produce exactly the same 128 token IDs and all recorded top-32 probability rows. The prefix replays at 0 and 32 also match exactly between builds. All four draft-3 generations accept 87/118 draft tokens, or 73.73%, over forty rounds.

Draft 0 and draft 3 choose the same output tokens, but their probability rows are not identical. The largest chosen-token log-probability difference is 0.12464; the largest shared top-32 difference is 1.42216. The corrected stock reference now reproduces the same differences exactly. This removes the evidence for an additional MoE-path numerical difference in these captured controls; it does not establish full-vocabulary logit equivalence, general acceptance invariance or equivalence for every input.

### Throughput and build provenance

Handoff `moe-decode-ab-20261102-091934-511712`, draft maximum 3, uses `55ee91f` against `45d51cb` for the uninstrumented `01-reference` phases. All four requests have 5121 prompt tokens, 128 completion tokens, content hash prefix `93595777`, and 74/156 accepted draft tokens (47.44%). These are comparable generation workloads within this run:

| State | Metric | Corrected reference | Candidate | Change |
| --- | --- | ---: | ---: | ---: |
| Cold | Prefill tokens/s | 351.05 | 498.96 | +42.14% |
| Warm | Prefill tokens/s | 456.12 | 579.40 | +27.03% |
| Cold | Decode tokens/s | 22.00 | 23.05 | +4.76% |
| Warm | Decode tokens/s | 34.93 | 36.06 | +3.22% |
| Cold | Request seconds | 20.3910 | 15.8057 | -22.49% |
| Warm | Request seconds | 14.8927 | 12.3901 | -16.80% |

Changes use the underlying timing precision; rounded console rates can differ slightly. These are single cold/warm observations, not confidence intervals or long-context measurements. The different acceptance percentage from the numerical fixture belongs to a different request, not a contradiction between builds in this A/B run.

The candidate `02-measure` and `03-profile` executables are still at `579880d`, before the cutoff and cropped-lookup service fixes. Their completions and draft counts differ from `01-reference`. The baseline uses the corrected `55ee91f` in all three phases. Therefore the candidate host byte counts, allocation peaks and GPU profile must not be presented as measurements of `45d51cb` or joined with its throughput as a current-build efficiency result. No profiler coverage warnings, unknown frees or unsupported allocation events are reported.

### Decode timeline evidence and next target

Raw profiler timestamps align with the HTTP monotonic request timestamps. Approximate decode windows use `monotonic_end_us - predicted_ms` through `monotonic_end_us`; the small HTTP/serialization tail is included. GPU durations below are interval unions per agent, not sums of overlapping activity. They describe the older candidate `579880d` and indicate where to inspect the current implementation:

| Older candidate activity | Cold decode, 8.279 s | Warm decode, 4.238 s |
| --- | ---: | ---: |
| XTX non-`batchMemOp` kernel union | 0.850 s | 0.963 s |
| XT non-`batchMemOp` kernel union | 0.931 s | 0.720 s |
| XTX `batchMemOp` wait union | 2.715 s | 0.00389 s |
| XT `batchMemOp` wait union | 1.301 s | 0.00279 s |
| Host `hipStreamSynchronize` union | 6.751 s / 10854 calls | 2.708 s / 10849 calls |

These are not additive wall-time components. Other wait helpers are included in the non-`batchMemOp` category; in particular, the cold XT window contains 0.218 s of `streamOpsWait`. Warm host-to-device copy unions are only 3.42 ms for the XTX and 4.76 ms for the XT; the XT-to-host copy union is 32.42 ms. The warm host records contain 2639 small-batch device lookups and no lookup misses. The corrected reference also has high host synchronization time: 2.782 s over 15690 calls in its 4.474 s warm decode window. Reducing the call count alone has not removed most of the waiting.

In the older candidate's warm HIP trace, 212 synchronizations immediately follow an event-record/event-wait pair and occupy 1.430 s; many such waits last about 24 ms. A second group immediately follows memcpy/synchronize and occupies 1.104 s. API adjacency is not a call stack or proof of causality. These timings include useful GPU execution and instrumentation overhead, and are not an achievable speedup estimate. They prioritize inspection of backend-copy/split barriers and DFlash input/state handoffs ahead of further warm-cache admission tuning or another small GEMM specialization. Cross-layer dependencies, copy completion, slot lifetime and buffer reuse still require ordering.

The older profile also records target compute reservations of 1176.75 -> 676.03 MiB on ROCm0, a 500.72 MiB difference, with ROCm1 unchanged at 646.23 MiB. The XTX process allocation peak differs by 445.25 MiB. These are old-build observations, not current physical-VRAM savings; allocation peaks include all HSA allocations and the two process peaks need not occur at corresponding execution points. Cache budgets remain unchanged.

### One focused current-candidate profile

No new native change is needed for the next capture. Rebuild only the candidate measurement executable using its existing ROCm cache, then collect only its `03-profile` phase. The test-tool-only `--candidate-profile-only` selection starts one fresh server with the same cold/warm fixture and archives the result; it requires no baseline or uninstrumented executable and emits no A/B throughput table. All candidate activation, acceptance, trace-completeness and profiler checks remain in place. Existing suite defaults are unchanged. Do not rerun the native correctness controls or the six-phase suite for this capture.

```fish
begin
    set -lx ROCM_PATH $HOME/opt/rocm-10.1
    set -lx HIP_PATH $ROCM_PATH
    set -lx LD_LIBRARY_PATH $ROCM_PATH/lib $LD_LIBRARY_PATH

    git pull --ff-only
    and cmake -S . -B build-rocm-moe-stream-measure -DLLAMA_MOE_MEASURE=ON
    and cmake --build build-rocm-moe-stream-measure --target llama-server ggml-hip -j28
    and python3 scripts/moe-measure/stream-ab.py --candidate-profile-only --draft-max 3
end
```

This capture can be compared with the existing corrected-reference profile for the same fixture. Its instrumented request timings remain diagnostic, not a replacement for uninstrumented throughput. A current trace must confirm the warm/cold bottlenecks before changing scheduler synchronization. No execution kernel, cache policy, graph, backend fallback or application runtime option is modified by this update.

Local validation: 25 focused Python cases pass (9 stream-suite, 3 decode-wrapper and 13 completion-diagnostic cases), including a mocked controller run that needs only the candidate measurement binary, starts only `03-profile` and preserves the handoff archive. The Python type check, EditorConfig check, CLI help check and `git diff --check` pass. No native rebuild or GPU/model run is needed for these tooling/documentation changes; the new physical capture remains open. The feature branch is not merged into production.

## 2026-11-02: cache-view fusions and repeated DFlash synchronization

The current candidate capture `moe-stream-ab-20261102-100257-793421` uses `f7cc734` and the same request bytes as the earlier A/B. Both requests produce content hash prefix `93595777` and accept 74/156 draft tokens. All 2874 layer groups per request are complete. Warm small-batch routing has 2639 device lookups, no misses and no expert H2D/D2D bytes. Cold small batches upload 13.5865 GiB of expert weights. Total expert H2D is 115.0606 GiB cold and 100.0683 GiB warm; expert D2D is zero. Target reservations are 676.03 MiB on ROCm0 and 646.23 MiB on ROCm1, retaining the observed 500.72 MiB ROCm0 reduction relative to the corrected reference. The XTX process HSA allocation peak is 445.25 MiB lower, not a direct measurement of driver VRAM.

The approximate warm decode window is 4.116 s. Its host stream-synchronization union is 2.688 s across 10810 calls; 1.643 s of those intervals overlap recorded GPU kernels/copies. The GPU kernel/copy union across both devices is 1.723 s. Device MoE `batchMemOp` unions are 4.02 ms and 2.79 ms. These quantities overlap and do not imply that 2.688 s can be removed. About 223170 kernel dispatches include 26596 Q8_1 quantizations. The host-submission intervals point primarily at target verify, but do not establish call-stack attribution or an achievable speedup.

### Implementation

On RDNA3 HIP, the backend now recognizes `MUL_MAT_ID -> weight VIEW -> MUL_MAT_ID -> GLU` with a shared input and compatible gate/up weights. The view must refer directly to an already allocated WEIGHTS bank with no computed producer. Moving this metadata-only view before the first matmul exposes the existing three-node gate/up/GLU fusion. No weight data is copied, and no new device kernel or quantization arithmetic is introduced. CUDA, Vulkan, dense matmuls and streaming-prefill operations do not enter this reorder.

Before allocation, eligible routed gate/up/GLU inputs are retained through the GLU output. This protects the activation, slot IDs and weight views from output aliasing when the existing fused MMVQ kernel runs. Eligibility for these allocation dependencies does not depend on query count, preserving the reserve/decode topology policy. Runtime dispatch keeps its existing type, batch, padding, graph-use and memory-overlap guards. Unsupported pairs, layouts and larger batches retain their existing dispatch. The actual reservation impact must still be checked on the physical model; longer input lifetimes can increase working memory.

`decode_device_inputs()` now calls the global target synchronization only when `n_queued_tokens` is nonzero. The counter is incremented before target execution and cleared only after scheduler streams, feature copies, MoE workers and performance accounting have finished. Target logits access normally performs that synchronization before DFlash injection. This removes the repeated drain after that completed work, while pending target work keeps the original synchronization and timing behavior. Existing feature-buffer reader events and overwrite protection remain. No additional producer-event system is needed for this case, and useful target execution time is not removed by this change.

The numerical backend fixture covers seven weight formats at widths 1 and 4, strided slot IDs, nonzero-offset bank views, a computed shared activation, width 8 fallback and different-input rejection. Direct backend comparisons pre-expand the weight views to exercise the existing fused arithmetic; they do not run scheduler graph optimization. Actual automatic hoisting and allocation lifetime behavior therefore require the model/scheduler run below. The existing DFlash device-input fixture now honors `--backend ROCm0` or `ROCm1`, using one sequence for the native GPU path; its default CPU two-sequence permutation test remains. It compares F16/Q8_0 KV state bytes, selector outputs, repeated buffer reuse, chunking and invalid-input handling.

### Focused physical validation

Use an incremental build and compare against the current working feature implementation, keeping the model and cache sizes fixed. Before replacing either candidate executable, save both complete `bin` directories once. The A/B launchers now put the selected executable's own directory first in `LD_LIBRARY_PATH`, so the saved baseline uses its saved shared libraries rather than the rebuilt ones. The existing ROCm library path remains available. Reuse the saved directories for repeated measurements of this change.

```fish
begin
    set -lx ROCM_PATH $HOME/opt/rocm-10.1
    set -lx HIP_PATH $ROCM_PATH
    set -lx LD_LIBRARY_PATH $ROCM_PATH/lib $LD_LIBRARY_PATH
    set -l before build-rocm-moe-before-verify-fusions

    if test -x $before/reference/llama-server; and test -x $before/measure/llama-server
        echo "Vorherige Builds werden wiederverwendet: $before"
    else
        test ! -e $before
        and mkdir $before
        and cp -a build-rocm-moe-stream-reference/bin $before/reference
        and cp -a build-rocm-moe-stream-measure/bin $before/measure
    end
    and git pull --ff-only
    and cmake -S . -B build-rocm-moe-stream-reference -DLLAMA_MOE_MEASURE=OFF -DLLAMA_BUILD_TESTS=ON
    and cmake --build build-rocm-moe-stream-reference --target llama-server test-backend-ops test-llama-archs -j28
    and cmake -S . -B build-rocm-moe-stream-measure -DLLAMA_MOE_MEASURE=ON
    and cmake --build build-rocm-moe-stream-measure --target llama-server ggml-hip -j28
    and ./build-rocm-moe-stream-reference/bin/test-backend-ops -b ROCm0 -o MUL_MAT_ID_CACHE_GLU
    and ./build-rocm-moe-stream-reference/bin/test-backend-ops -b ROCm1 -o MUL_MAT_ID_CACHE_GLU
    and ./build-rocm-moe-stream-reference/bin/test-llama-archs --test-dflash-device-inputs --backend ROCm0 -s 42
    and ./build-rocm-moe-stream-reference/bin/test-llama-archs --test-dflash-device-inputs --backend ROCm1 -s 42
    and python3 scripts/moe-measure/completion_diagnose.py --draft-max 0 \
        --baseline-reference build-rocm-moe-corrected-reference/bin/llama-server
    and python3 scripts/moe-measure/completion_diagnose.py --draft-max 3 \
        --baseline-reference build-rocm-moe-corrected-reference/bin/llama-server
    and python3 scripts/moe-measure/decode-ab.py --draft-widths 3 --profile \
        --baseline-reference $before/reference/llama-server \
        --baseline-measure $before/measure/llama-server
end
```

No old `test-moe-stream` sweep or extra draft-width sweep is required. The completion control still uses the corrected stock reference at `55ee91f`; the performance baseline is the saved, already tested MoE-feature build. Check tokens, probability rows, acceptance and reservations before attributing any change to performance. In the new GPU profile, eligible routed kernels should use `mul_mat_vec_q_moe<..., true>` and corresponding Q8_1/GLU launches should decline. A numerical backend test alone does not prove activation in the production graph or a throughput improvement. Remaining stream synchronization time must not be interpreted as wholly avoidable waiting.

Local validation: CPU Release builds of `test-backend-ops` and `test-llama-archs` pass. All 16 cache-view numerical cases pass on CPU, and the existing DFlash device/host fixture passes for F16 and Q8_0 KV, including state-byte and selector comparisons. The 26 focused Python cases pass (10 stream-suite, 3 decode-wrapper and 13 completion-diagnostic cases), as do the Python type check, EditorConfig and `git diff --check`. A temporary copy of the CPU `bin` directory resolves all five llama/ggml shared libraries from that copy with the new library-path prefix. The copy is removed after validation. No HIP/CUDA SDK or physical GPU is available here, so the HIP host code is not compiled locally, native fused arithmetic is not executed, and throughput, acceptance, graph reservation and peak allocation effects of this change remain open. No production-branch merge is made.

## 2026-11-02: batch scheduler input transfers

### Hardware results for the parent revision

The two `20261102-121606-804843` / `20261102-121830-683387` completion handoffs validate `2974c134` against the corrected reference at draft maxima 0 and 3. Tokens and complete recorded top-32 probability arrays match within and across builds, including prefix replays at 0 and 32. This does not measure full-vocabulary logits.

Handoff `moe-decode-ab-20261102-122034-456747` compares the preceding MoE feature against `2974c134`, not against stock execution. All requests have the same completion hash and 74/156 accepted drafts. The uninstrumented cold/warm decode rates are 22.30/34.90 versus 23.92/36.57 tokens/s; prefill is 500.24/576.03 versus 493.83/572.24 tokens/s. These single observations show +7.3%/+4.8% decode and -1.3%/-0.7% prefill, not confidence intervals or proof of regression-free performance. In the approximate warm profiler window, decode is slightly slower instead; profiler timing is not an uninstrumented speed verdict.

Fused routed kernels execute on both GPUs. Whole-session kernel dispatches decrease from 555757 to 539779 and Q8_1 quantizations from 55462 to 50136. Host H2D bytes and compute reservations are unchanged, with no material additional GPU allocation-peak reduction. The candidate's approximate warm decode window still contains 10706 `hipStreamSynchronize` calls. Their summed duration includes useful GPU execution and profiler overhead, and must not be treated as removable time.

### Scheduler change

For a scheduler with one copy of its compute storage, non-weight split inputs now share one destination drain. The allocator already places all split-input copies before that split's compute nodes; no computation is submitted between these copies. Repeating the destination drain for each independent input therefore protects the same preceding readers again. Existing asynchronous inter-backend copies retain their source/destination ordering, and a failed asynchronous copy still synchronizes its source before the synchronous fallback.

Host graph inputs up to 64 KiB use the backend's existing asynchronous setter when the destination has its default buffer type. Larger masks and embeddings retain synchronous copies, avoiding large stage-pool allocations and eviction of existing upload slots. One completion wait finishes all borrowed host reads before any expert-copy callback or scheduler return. Caller input storage can still be overwritten immediately after `graph_compute_async()` returns. On HIP this uses the existing malloc stage pool, including its existing settings and tensor filter; no new pool, allocation policy, runtime switch or input cache is added. Other buffer types and backends without an asynchronous setter retain synchronous copies. Three eligible HIP inputs replace three destination drains plus three synchronous buffer-copy waits with two backend drains; this call-count reduction is not a throughput prediction.

Multiple-copy schedulers retain the previous per-input path. Host expert weights and their callbacks retain the original copy helper. Graph construction, allocation lifetimes, reservations, conservative packed-mask coverage, arithmetic, routing, KV contents and cache policy are unchanged. A graph without non-weight split inputs adds no drain.

### Focused validation

`test-backend-sched` uses a CPU-backed deferred queue that borrows source pointers until synchronization. Eighteen cases cover setters present/absent, one/multiple scheduler copies, CPU-produced intermediates, host-weight callbacks, six graph reuses, caller input poisoning immediately after return, pending readers when the next call reuses input-copy storage, and the large-input fallback. The asynchronous single-copy case queues three host writes together and checks that only two backend synchronization calls precede compute submission. Its callback checks an actual preceding graph result. The optional `--backend ROCm0` / `ROCm1` mode runs nine small configurations at widths 1, 4 and 1024 on the selected real backend. With `--peer`, three more cases produce an input on the other GPU, covering asynchronous peer copies alongside host inputs and weight callbacks. This does not run the expensive MoE kernel sweep.

Keep the already validated `2974c134` binaries as the performance baseline. Save both complete `bin` directories before rebuilding. The launcher prefixes each selected binary's own directory in `LD_LIBRARY_PATH`, so the saved shared libraries remain part of that baseline.

```fish
begin
    set -lx ROCM_PATH $HOME/opt/rocm-10.1
    set -lx HIP_PATH $ROCM_PATH
    set -lx LD_LIBRARY_PATH $ROCM_PATH/lib $LD_LIBRARY_PATH
    set -l before build-rocm-moe-before-input-batching

    if test -x $before/reference/llama-server; and test -x $before/measure/llama-server
        echo "Vorherige Builds werden wiederverwendet: $before"
    else
        test ! -e $before
        and mkdir $before
        and cp -a build-rocm-moe-stream-reference/bin $before/reference
        and cp -a build-rocm-moe-stream-measure/bin $before/measure
    end
    and git pull --ff-only
    and cmake -S . -B build-rocm-moe-stream-reference -DLLAMA_MOE_MEASURE=OFF -DLLAMA_BUILD_TESTS=ON
    and cmake --build build-rocm-moe-stream-reference --target llama-server test-backend-sched -j28
    and cmake -S . -B build-rocm-moe-stream-measure -DLLAMA_MOE_MEASURE=ON
    and cmake --build build-rocm-moe-stream-measure --target llama-server ggml-hip -j28
    and ./build-rocm-moe-stream-reference/bin/test-backend-sched
    and ./build-rocm-moe-stream-reference/bin/test-backend-sched --backend ROCm0 --peer ROCm1
    and ./build-rocm-moe-stream-reference/bin/test-backend-sched --backend ROCm1 --peer ROCm0
    and python3 scripts/moe-measure/completion_diagnose.py --draft-max 0 \
        --baseline-reference $before/reference/llama-server
    and python3 scripts/moe-measure/completion_diagnose.py --draft-max 3 \
        --baseline-reference $before/reference/llama-server
    and python3 scripts/moe-measure/decode-ab.py --draft-widths 3 --profile \
        --baseline-reference $before/reference/llama-server \
        --baseline-measure $before/measure/llama-server
end
```

Local validation: CPU Release and Debug builds pass all 18 deferred-queue cases; the Debug run also enables AddressSanitizer and UBSan. LeakSanitizer cannot run under this environment's process tracing, so leak detection is disabled for that run. All nine real CPU-backend configurations pass. EditorConfig and `git diff --check` pass. No new Python or kernel code is introduced.

The HIP build, both physical backend fixtures, production logits/DFlash acceptance, Vulkan execution and throughput/peak-allocation measurements remain open. This environment has no HIP SDK or physical GPU. No production-branch merge is made.

### Test callback stream ordering

The first physical run passes all deferred cases, the four ROCm0 width-1 configurations and the first two width-4 configurations, then fails the width-4 multiple-copy callback assertion. That scheduler branch retains the old execution path. The test's direct buffer getter does not order its read after the backend's queued compute: a GPU event wait orders the GPU queue, not the callback's CPU read. The callback now queues `tensor_get_async` on the supplied backend and synchronizes that backend before checking the value, matching the existing production MoE callback's readback pattern. Production code and numerical tolerances are unchanged.

The deferred fixture now implements same-queue GPU events and queued reads. Its event wait preserves FIFO ordering without draining the CPU queue, while event synchronization can conservatively drain the queue. With these events the original callback reproduces the same assertion locally; after the readback correction all 18 cases pass again in Release and under ASan/UBSan (leak detection remains unavailable), as do the nine CPU configurations. Event-use assertions prevent silently falling back to the earlier no-event fixture.

Only `test-backend-sched` needs rebuilding for this correction, with `-j28`. Keep the saved `build-rocm-moe-before-input-batching` baseline and the already built server binaries. Rerun the deferred fixture and both `--backend ... --peer ...` GPU commands, then resume the two completion controls and draft-3 A/B command above. The corrected physical GPU tests and subsequent model/performance results remain open.

## 2026-11-02: finish small host uploads before peer dependencies

### Results of the input-batching round

The supplied console log passes all 18 deferred fixtures and all twelve configurations on each physical GPU, including peer copies in both directions. Completion handoffs `20261102-163129-895170` and `20261102-163359-542526` compare the saved input-batching baseline against the candidate at draft maxima 0 and 3. All repeated tokens, complete recorded top-32 probability arrays and prefix replays at 0 and 32 match exactly. The greedy draft-3 fixture accepts 87/118 drafts in both builds; the different performance request accepts 74/156 in all phases.

Handoff `moe-decode-ab-20261102-163548-631482` has native build IDs `2974c1347` and `22552b3a7` in both measurement phases and the uninstrumented runs. The repository HEAD `050641b` is the later test-only correction, not a different server execution path. The numerical handoffs record different `libggml-base` hashes and the expected saved-library path prefixes despite identical main-executable hashes.

| Uninstrumented metric | Baseline | Input batching |
| --- | ---: | ---: |
| Cold prefill tokens/s | 504.04 | 504.99 |
| Warm prefill tokens/s | 574.51 | 584.78 |
| Cold decode tokens/s | 22.97 | 23.56 |
| Warm decode tokens/s | 36.38 | 37.09 |
| Cold request seconds | 15.7226 | 15.5627 |
| Warm request seconds | 12.4346 | 12.2101 |

This is one A/B pair, not a stable-throughput or long-context guarantee. The profiled cold decode is slower instead. H2D bytes, compute reservations, GPU allocation peaks and all 539779 whole-session kernel dispatches are unchanged. The warm host trace has 2639 device lookups with no misses in both builds. Cache admission cannot remove more expert uploads from that captured warm-decode workload.

Approximate decode windows again use HTTP monotonic end minus native `predicted_ms`. Warm stream synchronizations decrease from 10706 to 4053, but their time union only decreases from 2652.65 to 2592.45 ms. Intervals overlapping recorded GPU activity account for 1632.90 and 1610.37 ms, respectively. The durations include useful GPU work and profiler overhead, not removable CPU overhead. Grouping by graph-begin and first-reservation timestamps places 1223.93 ms of candidate waits longer than 0.5 ms inside target graph submission and 999.62 ms after it. Draft submission and its subsequent interval contain 147.83 and 108.62 ms. These are graph regions, not captured call stacks.

### Transfer-order correction

The source confirms an avoidable ordering in the single-copy input helper. A peer copy can enqueue an event wait on the destination stream before small host-input uploads. Completing the borrowed host reads at the end of that group then also waits for the earlier peer dependency. The CPU cannot submit the split's GPU work until that wait completes. The trace's peer/event/upload sequences are consistent with this mechanism; they do not establish a speedup bound.

The helper now completes eligible small host-input uploads first, then submits all remaining non-weight inputs in their previous relative order. Only the existing asynchronous host-input path is moved: the 64-KiB limit, buffer-type checks, stage-pool settings, large-copy fallback, host expert callbacks and multiple-copy path are retained. The initial destination drain still protects previous readers. Borrowed host storage is fully read before caller return; existing device-copy events and source ordering protect peer data. No graph compute occurs between these input copies, and the allocator already places every split input before the split's compute nodes. No allocation plan, graph topology, arithmetic, cache policy or runtime switch changes. GPU calculation time remains necessary even when its CPU wait is moved out of graph submission.

The new deferred peer fixture snapshots on the producer queue after its compute and consumes the snapshot on the destination queue. It reproduces the old host-upload completion draining that peer dependency, then verifies that the corrected helper submits compute without such a drain. It also checks six graph reuses, previous-reader protection and immediate host-input poisoning without timing thresholds. There are now 19 default cases. With `--peer`, the real-backend fixture adds a peer case without a host-weight callback at each width, retaining the existing callback case: fifteen configurations per selected GPU.

Local validation passes all 19 cases in CPU Release and Debug with ASan/UBSan, plus all nine real CPU-backend configurations. Leak detection remains disabled because LeakSanitizer cannot run under this environment's process tracing. The old transfer order fails the new peer-drain assertion before this correction. EditorConfig, ASCII checks for changed C++ lines and `git diff --check` pass.

### Hardware check

Save the currently validated complete `bin` directories as a new baseline before rebuilding. Keep the earlier baseline folders. This round needs the short scheduler tests, one draft-3 completion diagnostic (including its non-speculative fixed-prefix replays), and the existing draft-3 A/B profile. It does not need a new MoE kernel or draft-width sweep.

```fish
begin
    set -lx ROCM_PATH $HOME/opt/rocm-10.1
    set -lx HIP_PATH $ROCM_PATH
    set -lx LD_LIBRARY_PATH $ROCM_PATH/lib $LD_LIBRARY_PATH
    set -l before build-rocm-moe-before-host-input-order

    if test -x $before/reference/llama-server; and test -x $before/measure/llama-server
        echo "Vorherige Builds werden wiederverwendet: $before"
    else
        test ! -e $before
        and mkdir $before
        and cp -a build-rocm-moe-stream-reference/bin $before/reference
        and cp -a build-rocm-moe-stream-measure/bin $before/measure
    end
    and git pull --ff-only
    and cmake -S . -B build-rocm-moe-stream-reference -DLLAMA_MOE_MEASURE=OFF -DLLAMA_BUILD_TESTS=ON
    and cmake --build build-rocm-moe-stream-reference --target llama-server test-backend-sched -j28
    and cmake -S . -B build-rocm-moe-stream-measure -DLLAMA_MOE_MEASURE=ON
    and cmake --build build-rocm-moe-stream-measure --target llama-server ggml-hip -j28
    and ./build-rocm-moe-stream-reference/bin/test-backend-sched
    and ./build-rocm-moe-stream-reference/bin/test-backend-sched --backend ROCm0 --peer ROCm1
    and ./build-rocm-moe-stream-reference/bin/test-backend-sched --backend ROCm1 --peer ROCm0
    and python3 scripts/moe-measure/completion_diagnose.py --draft-max 3 \
        --baseline-reference $before/reference/llama-server
    and python3 scripts/moe-measure/decode-ab.py --draft-widths 3 --profile \
        --baseline-reference $before/reference/llama-server \
        --baseline-measure $before/measure/llama-server
end
```

The new HIP build, physical peer tests, production numerical/acceptance comparison, Vulkan execution, end-to-end performance and allocation peaks remain hardware checks. No HIP SDK or physical GPU is available here. No production-branch merge is made.

## 2026-11-02: dense verify GLU and separate DFlash reserves

### Parent hardware results

The `20261102-173033-138119` completion handoff validates `b8b49e07` against `22552b3a`: tokens and all recorded probability rows match, including prefix replays. The corresponding `173230-321333` A/B has identical completion hashes and 74/156 accepted drafts. Uninstrumented cold decode is 23.31 -> 24.52 tokens/s; warm decode is 37.36 -> 37.60 tokens/s. The single warm observation (+0.6%) is not evidence of a stable speedup.

Warm target-submission intervals shrink from 1.444 s to 0.223 s, but much of the stream wait moves to result retrieval. Transfer bytes, kernel counts and GPU allocation peaks do not change. Removing more synchronization calls is not equivalent to removing the GPU work they wait for.

### Dense verify fusion

The initial RDNA3 HIP implementation enabled contiguous two-dimensional Q6_K/Q8_0 gate/up pairs without bias at widths 2-4. The hardware results below narrow this to Q6_K. Gate and up share one Q8_1 input quantization; the separate GLU launch and second input quantization disappear. Dot products, reductions and quantization use the existing implementations. One-token dispatch, routed MoE paths and unsupported/bias/batched layouts retain their previous behavior.

Allocation dependencies keep the weights and activation alive through the fused output. This policy is independent of query width so reserve and runtime plans agree; it can modestly increase the target's conservative reservation. There are no new runtime controls or caches.

### DFlash2 reservation

Single-sequence DFlash2 with selector metadata and layer splitting reserves host/device F1 ingestion and the F2 noise graph at the GGUF block size. F1 covers both the full ubatch and one fewer row, following the hardware results below. The device measure graph includes gathers, concatenations and conservative source storage on the FC device before the target's device inputs exist. The no-allocation fit pass takes the maximum per backend across these layouts. Large F1 batches keep the configured batch/ubatch sizes.

Recovery after F1 reserves only bounded F2; it does not repeat the F1 measurements. A noise batch larger than the current bound extends it before execution and retains the larger bound for later recoveries. Such nonstandard batches can grow the compute buffers and require additional free memory. Multi-sequence contexts, tensor splitting, and drafts without the selector keep the original reservation policy. The target reserve and its packed KQ mask protection are unchanged; bounded F2 still reserves its packed mask whenever required, including M-RoPE.

The old 1024 x 248320 F32 noise-logit tensor is nominally 970 MiB. Actual production savings require per-GPU measurement: F1 workspaces, small F2, allocator overlap and padding still need memory. The existing MoE cache is not enlarged automatically.

### Validation and physical run

Local CPU Release validation passes the 17 focused `MUL_MAT_VERIFY_GLU` cases, the DFlash device/host fixture, graph recovery, and existing DFlash vision tests. The reservation fixture uses a 4096-token vocabulary, M-RoPE and 32-row ingest capacity. Compute reservation is 164992 versus 589824 bytes with full-noise reserve. F1/F2 logits and serialized rollback state match exactly through widths 4, 8, 4; the larger bound is retained, normal F1/F2 does not grow the buffers, and per-buffer-type no-allocation estimates cover actual reservations. F16/Q8_0 device/host KV and selector comparisons and the two-sequence fallback remain covered. These CPU tests do not execute HIP arithmetic.

The DFlash fixture also passes in Debug with AddressSanitizer and UndefinedBehaviorSanitizer; leak detection is disabled because it cannot run under the local ptrace setup. Native device-input cases assert that alternating F1/F2 does not grow the initial per-buffer-type compute reserves. That assertion remains a physical GPU check.

No HIP SDK or physical GPU is available here. The HIP build, fused numerical results, full-model acceptance, throughput and GPU peaks remain open. Vulkan runtime validation is also unavailable. Compare against saved `b8b49e07` binaries with unchanged cache budgets. The existing suite records reservations and peak allocations per device; its uninstrumented run decides speed.

Save the current binaries before pulling, then run this in fish:

```fish
begin
    set -lx ROCM_PATH $HOME/opt/rocm-10.1
    set -lx HIP_PATH $ROCM_PATH
    set -lx LD_LIBRARY_PATH $ROCM_PATH/lib $LD_LIBRARY_PATH
    set -l before build-rocm-moe-before-verify-reserve

    if test -x $before/reference/llama-server; and test -x $before/measure/llama-server
        echo "Vorherige Builds werden wiederverwendet: $before"
    else
        test ! -e $before
        and mkdir $before
        and cp -a build-rocm-moe-stream-reference/bin $before/reference
        and cp -a build-rocm-moe-stream-measure/bin $before/measure
    end
    and git pull --ff-only
    and cmake -S . -B build-rocm-moe-stream-reference -DGGML_HIP=ON -DGPU_TARGETS='gfx1100;gfx1101' -DLLAMA_MOE_MEASURE=OFF -DLLAMA_BUILD_TESTS=ON
    and cmake --build build-rocm-moe-stream-reference --target llama-server test-backend-ops test-llama-archs -j28
    and cmake -S . -B build-rocm-moe-stream-measure -DGGML_HIP=ON -DGPU_TARGETS='gfx1100;gfx1101' -DLLAMA_MOE_MEASURE=ON
    and cmake --build build-rocm-moe-stream-measure --target llama-server ggml-hip -j28
    and ./build-rocm-moe-stream-reference/bin/test-backend-ops -b ROCm0 -o MUL_MAT_VERIFY_GLU
    and ./build-rocm-moe-stream-reference/bin/test-backend-ops -b ROCm1 -o MUL_MAT_VERIFY_GLU
    and ./build-rocm-moe-stream-reference/bin/test-llama-archs --test-dflash-device-inputs --backend ROCm0 -s 42
    and ./build-rocm-moe-stream-reference/bin/test-llama-archs --test-dflash-device-inputs --backend ROCm1 -s 42
    and python3 scripts/moe-measure/completion_diagnose.py --draft-max 0 \
        --baseline-reference $before/reference/llama-server
    and python3 scripts/moe-measure/completion_diagnose.py --draft-max 3 \
        --baseline-reference $before/reference/llama-server
    and python3 scripts/moe-measure/decode-ab.py --draft-widths 3 --profile \
        --baseline-reference $before/reference/llama-server \
        --baseline-measure $before/measure/llama-server
end
```

Eligible dense kernels should change to `mul_mat_vec_q<..., true, ...>` at widths 2-4, with fewer Q8_1 and GLU launches. Routed `mul_mat_vec_q_moe` is already fused and is not evidence for this change. Check draft and target reservations separately: the target can retain or slightly increase its reserve while the draft shrinks. The two implementation commits can be reviewed or reverted separately. No production-branch merge is made.

## 2026-11-02: physical results, Q8 rollback and partial F1 reserve

The `233917-924358` and `234140-876004` completion handoffs record matching tokens and complete top-32 probability arrays, including prefix replays at 0 and 32. The later launcher audit below shows that both sides actually loaded `a5cf563b`; these controls establish candidate repeatability, not a `b8b49e07`/`a5cf563b` probability comparison. The independently launched `moe-decode-ab-20261102-234333-737798` performance requests have identical hashes, 5121 prompt tokens, 128 completions and 74/156 accepted drafts.

Uninstrumented decode is 23.45 -> 23.60 tokens/s cold and 36.37 -> 37.39 warm. The instrumented warm controls are effectively unchanged (37.25 -> 37.30 and 31.72 -> 31.75); these are diagnostic controls, not independent production speed measurements. The 10.1% warm prefill gain in the uninstrumented pair is not repeated in the instrumented pair. A stable larger end-to-end speedup is not established.

The draft's measured compute high-water and total traced GPU allocation peaks both decrease. Target compute reservations and expert H2D/D2D bytes are unchanged; cache budgets remain 15200/9600 MiB.

| GPU | Draft compute before | Draft compute after | Reduction in traced GPU allocation peak |
| --- | ---: | ---: | ---: |
| RX 7900 XTX | 161.37 MiB | 18.10 MiB | 143.28 MiB |
| RX 7800 XT | 1041.38 MiB | 109.90 MiB | 931.48 MiB |

The sum of the per-device peak reductions is 1074.76 MiB (1.05 GiB). The tracer reports no coverage warnings or unknown frees; this is observed process allocation data, not an OS-wide VRAM reading. Draft host-compute reservation increases by about 50 MiB to cover host F1 fallback.

### Fusion decision from complete sections

Kernel-launch correlations identify matching warm decode sections, including input quantization and the GLU epilogue. The table sums GPU spans from the first quantization start to the last epilogue/fused-matmul end; these spans are not an end-to-end speedup bound.

| Section, width 4 | Count | Before | Fused |
| --- | ---: | ---: | ---: |
| Q6_K, RX 7900 XTX | 208 | 5.372 ms | 4.176 ms |
| Q6_K, RX 7800 XT | 104 | 3.622 ms | 2.462 ms |
| Q8_0 draft FFN, RX 7900 XTX | 208 | 19.459 ms | 23.925 ms |
| Q8_0 draft FFN, RX 7800 XT | 52 | 6.949 ms | 6.706 ms |

The Q6_K path is retained. Dense multi-token Q8_0 gate/up returns to its original dispatch: its dominant XTX workload regresses despite fewer launches, and the XT improvement is small. This keeps a simple type guard instead of a new per-shape/per-device tuning table. One-token and routed Q8_0 fusions are unaffected. Whole-session kernel counts fell by 3501 at `a5cf563b`; this alone did not establish a throughput gain. Performance of widths 2 and 3 remains unmeasured here.

### Nearly full F1 batches

The draft's XTX reserve stays at 18.10 MiB, but its XT reserve grows from 100.0039 to 109.8965 MiB at graph 7, a 1023-token F1 ingest. Reserving only the 1024-row layout missed that allocator placement. Initialization now measures both `n_ubatch` and `n_ubatch - 1` for host and device F1, merging per-backend maxima in the fit pass as well. F2 recovery still does not repeat F1 measurements. Global target and packed-mask reservation policy are unchanged.

The focused fixture now uses five feature streams, 1024-row capacity and F1 widths 1023, 1024 and 12 with F2 widths 4, 8 and 4, for F16 and Q8_0 KV. Native device-input coverage adds a 31-row batch split into 16 and 15 rows. It checks logits, serialized rollback state, retained larger-noise bounds, per-buffer-type fit estimates and normal-cycle allocation growth. The physical 2560-wide two-GPU allocation behavior still needs validation; CPU passing alone does not reproduce that GPU allocator boundary.

The updated fixture passes locally in CPU Release and Debug ASan/UBSan builds (LeakSanitizer disabled because of the container's ptrace restriction). Compact/full-noise CPU compute reservations are 15765504/22188032 bytes with F16 KV and 15847424/22925312 bytes with Q8_0 KV; these fixture sizes are not production VRAM measurements. Logits and serialized rollback states match exactly. EditorConfig and `git diff --check` pass. No HIP compiler or supported GPU is available locally.

Fixture correction on 2026-11-03: the initial 31-row GPU case incorrectly submitted all rows in one non-causal call with `n_ubatch=16`. The test now splits both device and host F1 calls at the ubatch boundary, matching the speculative caller. Its two-sequence CPU case uses 15 positions per sequence (30 rows), reproducing the same assertion before the fix and checking 16/14-row calls afterward; the single-sequence GPU case uses 16/15-row calls. Only the test and this document change; native GPU validation remains open.

The next hardware trial at `66867df` reaches the compute-buffer no-growth assertion. Its stack trace does not identify the buffer type, phase or byte increase, so the cause remains unresolved. The fixture now reports each new high-water beyond the initial bound after device F1 chunks, state readback, F2 noise and rollback, including backend, KV type, chunk width/offset and initial/previous/current bytes. It completes the remaining numerical checks and returns a failure code if any compute buffer exceeded the original bound. The bound is not relaxed. These reports exist only in the test binary; production execution and reservation are unchanged.

CPU coverage now includes both single-sequence optimized reservation and the existing two-sequence fallback. Both F16/Q8_0 cases pass in Release and Debug ASan/UBSan builds. The single-sequence CPU compute reservation remains unchanged through the tested cycles (246336 bytes for F16, 328256 for Q8_0). This does not reproduce the GPU growth. The next required input is the native `DFlash2 reserve growth:` report, not another end-to-end benchmark.

Re-use the saved `build-rocm-moe-before-verify-reserve` reference from `b8b49e07` and unchanged cache budgets. No new baseline copy or draft-width sweep is needed. Run this incremental fish block:

```fish
begin
    set -lx ROCM_PATH $HOME/opt/rocm-10.1
    set -lx HIP_PATH $ROCM_PATH
    set -lx LD_LIBRARY_PATH $ROCM_PATH/lib $LD_LIBRARY_PATH
    set -l before build-rocm-moe-before-verify-reserve

    test -x $before/reference/llama-server
    and test -x $before/measure/llama-server
    and git pull --ff-only
    and cmake -S . -B build-rocm-moe-stream-reference -DGGML_HIP=ON -DGPU_TARGETS='gfx1100;gfx1101' -DLLAMA_MOE_MEASURE=OFF -DLLAMA_BUILD_TESTS=ON
    and cmake --build build-rocm-moe-stream-reference --target llama-server test-llama-archs -j28
    and cmake -S . -B build-rocm-moe-stream-measure -DGGML_HIP=ON -DGPU_TARGETS='gfx1100;gfx1101' -DLLAMA_MOE_MEASURE=ON
    and cmake --build build-rocm-moe-stream-measure --target llama-server ggml-hip -j28
    and ./build-rocm-moe-stream-reference/bin/test-llama-archs --test-dflash-device-inputs --backend ROCm0 -s 42
    and ./build-rocm-moe-stream-reference/bin/test-llama-archs --test-dflash-device-inputs --backend ROCm1 -s 42
    and python3 scripts/moe-measure/completion_diagnose.py --draft-max 3 \
        --baseline-reference $before/reference/llama-server
    and python3 scripts/moe-measure/decode-ab.py --draft-widths 3 --profile \
        --baseline-reference $before/reference/llama-server \
        --baseline-measure $before/measure/llama-server
end
```

Check that the normal 1023-row ingest no longer grows the draft reserve, Q8_0 dense kernels return to the original path, and Q6_K fused sections remain active. Updated HIP compilation, native fixture results, production probabilities/acceptance and performance remain physical checks. No production-branch merge is made.

## 2026-11-03: external F1 source lifetime

The follow-up on gfx1100 and gfx1101 identifies the same increase on both cards, at the first 16-row device F1 chunk:

| KV | Initial GPU compute | First F1 peak | Increase |
| --- | ---: | ---: | ---: |
| F16 | 164480 bytes | 180864 bytes | 16384 bytes |
| Q8_0 | 246400 bytes | 262784 bytes | 16384 bytes |

All native K/V, selector and graph-transition numerical checks pass. The 1023/1024-row reservation fixture also passes on both GPUs. This failure is at a full F1 chunk, not a new query-width or partial-batch boundary; it does not justify another shape threshold or a fixed 16-KiB margin.

The original device F1 measure graph allocates its synthetic source tensors inside the compute allocator. Runtime source tensors already occupy external target staging. These cases have different source lifetimes and allocator reuse, so the first layout is not a guaranteed upper bound for the second. The reserve now measures both layouts for the full and nearly full F1 widths. The external layout uses a zero-byte backend buffer descriptor owned by the graph input, following ggml's existing no-allocation planning convention. It creates no source payload or VRAM allocation, and the graph is never executed.

The original owned-source measure remains in the per-backend maximum, preserving its conservative source-storage budget for fit. F2 recovery still measures only bounded noise; global packed KQ-mask reservation, runtime attention arithmetic and cache policy are unchanged. There are no new user controls or caches.

The focused fixture additionally verifies that no-allocation fit estimates cover separate owned/external F1 measurements for every backend buffer type. CPU Release and Debug ASan/UBSan pass for F16/Q8_0, single and multiple sequences, full/partial F1 ingestion, logits, selector lattice and serialized rollback (LeakSanitizer disabled because of the container's ptrace restriction). Its CPU compute sizes are unchanged.

The native follow-up at `fa5789c` passes on both gfx1100 and gfx1101 with F16 and Q8_0 KV. There are no reserve-growth or reserve-failure reports through the 16/15-row F1 chunks, subsequent 1/4-row inputs, F2 noise and rollback. K/V and selector comparisons pass, as do the full/partial F1 logits and fit checks.

The synthetic 1024-row fixture reports the following aggregate compute reservations (all backend buffer types summed, not production VRAM):

| KV | Compact F1/F2 reserve | Full-noise reference |
| --- | ---: | ---: |
| F16 | 16846848 bytes (16.07 MiB) | 30613504 bytes (29.20 MiB) |
| Q8_0 | 17010688 bytes (16.22 MiB) | 31432704 bytes (29.98 MiB) |

Both compact figures increase by exactly 1 MiB versus the previous hardware trial, matching one 256-wide F32 feature buffer at 1024 rows. The 16-row failure was the corresponding 16-KiB difference. A subsequent production A/B run is still needed to measure process peaks and throughput with this correction; no speedup is claimed for changing reservation alone. Keep the saved `b8b49e07` baseline, draft maximum 3 and unchanged cache budgets for that comparison.

## 2026-11-03: production validation and numerical-launcher correction

Handoff `moe-decode-ab-20261103-011409-070969` uses the saved pre-reservation baseline and `fa5789c`, with unchanged 15200/9600-MiB cache budgets and the same 5121-token prompt/128-token completion. All twelve performance requests have the same completion hash and accept 74/156 drafts. The launchers prefix each selected binary's own directory in `LD_LIBRARY_PATH`. The raw traces independently confirm different implementations: baseline Q6_K is unfused with the old draft reservations, whereas the candidate uses fused Q6_K, unfused Q8_0 and compact draft reservations.

| Uninstrumented metric | Baseline | Candidate | Change |
| --- | ---: | ---: | ---: |
| Cold prefill tokens/s | 510.57 | 506.17 | -0.86% |
| Warm prefill tokens/s | 582.98 | 587.90 | +0.84% |
| Cold decode tokens/s | 23.40 | 23.61 | +0.87% |
| Warm decode tokens/s | 37.38 | 37.24 | -0.37% |
| Cold request seconds | 15.4859 | 15.5262 | +0.26% |
| Warm request seconds | 12.2102 | 12.1500 | -0.49% |

This pair establishes no stable throughput gain or material regression. Instrumented controls have different overhead and must not be averaged with the uninstrumented pair as additional production repetitions.

| GPU | Baseline draft compute | Candidate draft compute | Reduction in process GPU allocation peak |
| --- | ---: | ---: | ---: |
| RX 7900 XTX | 161.37 MiB | 18.10 MiB | 143.28 MiB |
| RX 7800 XT | 1041.38 MiB | 110.00 MiB | 931.37 MiB |

The sum of per-device peak reductions is 1074.65 MiB (1.05 GiB). Allocation tables have no coverage warnings, unknown frees or unsupported events. Draft compute is constant through both requests; the previous late increase is gone. Target compute high-water remains 676.03/646.23 MiB. The draft retains about 50 MiB more host-compute reserve; traced host allocation peak is 41.60 MiB higher. These are process allocation measurements, not OS-wide VRAM readings. Graph-plan reallocation messages still occur; they do not imply compute-buffer byte growth.

### Remaining decode cost

The warm host trace has 2639 small target MoE layer batches, all cache hits with zero expert H2D/D2D bytes, for both builds. Cache admission cannot remove uploads from this captured warm workload. Cold small batches upload 7330.27 MiB on ROCm0 and 6582.28 MiB on ROCm1, so cache coverage and prefill-to-decode preparation remain relevant for cold and changing workloads.

Complete warm Q6_K gate/up/GLU section spans fall from 9.013 to 6.630 ms over 312 sections. Q8_0 draft FFN spans return to baseline (26.320 versus 26.292 ms). The Q6_K saving is about 2.38 ms across 128 generated tokens, too small to explain a large end-to-end gain. Whole-session kernel dispatches fall from 539779 to 537853.

The approximate warm decode window is 3996.51 ms. The candidate executes 187528 target kernels and 20020 draft-generation kernels; 20713 target launches quantize Q8_1 activations. The target MoE kernels include IQ2_S, IQ4_NL and IQ3_XXS: the model's package label must not be treated as one uniform kernel quantization. The next kernel investigation should inspect common-input projection/quantization and complete HC/projection subgraphs, rather than expect another isolated shared-FFN fusion to change throughput substantially. This is an investigation direction, not a demonstrated speedup or a new implementation.

There are 3952 `hipStreamSynchronize` calls in that warm window, with a 2528.94-ms time union. Recorded GPU kernel/copy activity has a 1693.70-ms union across both cards. These intervals overlap, and the API waits include GPU execution and profiler overhead; neither the synchronization duration nor the remaining trace gaps are a removable-overhead estimate. The trace has no call stacks. Earlier input-order changes already moved much of the target wait from submission to output retrieval. Removing more calls without tracing the actual dependency would not establish more parallelism.

### Completion diagnostic library path

The separate `moe-completion-diagnose-20261103-011156-705915` handoff has identical tokens and recorded top-32 arrays, but both `/props` responses identify `b12054-fa5789c93`, and both traces reserve 18.10/110.00 MiB for the draft. Its baseline launcher selected the saved executable without prefixing the saved library directory. The executable's original library search path therefore selected the current build's libraries. Disk checksums of the files beside the saved executable did not establish which libraries were loaded.

This handoff validates repeatability of the candidate, not cross-build probability equivalence. The same issue is confirmed in the `233917` and `234140` controls, where both sides report `a5cf563b`. Cross-build probability conclusions from other archived-executable controls remain provisional until their library origin is checked. The performance A/B launchers already set the correct prefix and are unaffected; their matching generation hashes and DFlash counts remain valid evidence.

`completion_diagnose.py` now prefixes the selected binary's own directory immediately before invocation, using the same quoting and inherited-path handling as the performance launcher. A regression test with a saved path containing spaces and an inherited current-build path fails before this correction. All 14 completion-diagnostic unit tests, `ty 0.0.88` checks and EditorConfig checks pass afterward. This changes measurement tooling only; the server requires no rebuild.

One corrected draft-3 completion control is needed, using the existing binaries. Another performance A/B or GPU kernel sweep is not needed for the launcher fix:

```fish
git pull --ff-only
and python3 scripts/moe-measure/completion_diagnose.py --draft-max 3 \
    --baseline-reference build-rocm-moe-before-verify-reserve/reference/llama-server
```

The expected reference build is `b8b49e07`, with its old 161.37/1041.38-MiB draft reservation. The corrected cross-build top-32 result remains open. No production-branch merge is made.

## 2026-11-03: HC down-projection candidate for target verify

The next change targets the BF16 HC down-projection, not expert transfers. In the latest warm trace all small MoE batches hit the cache. The interval between `publish_lookup` and `finish_lookup` totals 15.45 ms on ROCm0 and 12.54 ms on ROCm1 over 2544 lookups. This includes graph scheduling, not just the memory wait. It is too small to treat the lookup wait as the main remaining bottleneck.

The HC down-projection has K=10240, M=320 and four queries. Its existing MMF launch has only ten blocks, with eight waves in each block. There are 3120 such launches on ROCm0 (92.35 ms) and 1924 on ROCm1 (52.21 ms). The following scale/SiLU kernels add work and graph nodes. These measured costs motivate a candidate; they do not establish its speedup.

### Kernel and dispatch

The candidate assigns each of the old eight warp partitions to its own block, giving 80 blocks for the production shape. It reuses the existing BF16 WMMA loop. Each partition keeps the same K start, K stride and instruction order. A second kernel sums partitions 0 through 7 in the original order, then applies the existing scale/bias expression and SiLU helper. There are two launches instead of the previous matmul, scale and SiLU launches.

Activation conversion, weight types and attention arithmetic are unchanged. The graph retains its original GGML operations; the backend recognizes the adjacent `MUL_MAT -> SCALE -> SILU` chain. Existing subgraph-output and memory-overlap checks protect fusion. Allocation dependencies keep its inputs alive through the last node and are batch independent, as for the existing GLU fusions. No graph reordering, new runtime option or cache is introduced.

Automatic dispatch is limited to RDNA3 wave32, dense contiguous BF16 weights/F32 activations and output, 4-8 queries, 32-512 output rows in multiples of 32, and K=8192-65536 in multiples of 512. The model's K=10240/M=320 case fits. Other types, shapes, backends, hints and observable intermediate outputs keep their existing path. Plain matmuls and widths 1-3 keep their original dispatch. Prefill is not switched to split K. QSA, KV storage, MoE policy, DFlash inputs and checkpoint handling are not changed.

The partial payload is 40 KiB for K=10240/M=320/four queries and at most 128 KiB per eligible operation, using the existing temporary backend pool. Pool allocation rounding and graph allocation dependencies still need checking in production peaks. The previous 1.05-GiB draft-reservation saving is not a measured result for this new candidate yet.

### Validation status

Local CPU CMake configuration/build and the 19 deferred scheduler cases pass. A host index-coverage check verifies unique partial writes for supported row/query boundaries, and checks that the old dispatcher chooses eight warps for every supported K. `git diff --check` and EditorConfig checks pass. No HIP compiler is installed here: configuration stops at `Failed to find HIP root directory`. The new HIP source has not been compiled or run here; GPU numerical equivalence, performance and memory peaks remain open. No inference speedup is claimed.

`test-hip-mmf-thin` checks the production kernel against the existing eight-warp MMF kernel. It also evaluates the actual GGML chain through the scheduler/allocator. It requires bitwise equality, without raising tolerances. Cases cover K=8192/10240/16384/65536, M=32/320/512, widths 4-8, plain and fused results, changing/zero/tiny inputs, poisoned scratch, tail guards, nonzero bias and a retained intermediate that must prevent fusion. Only the fused chain is enabled in inference; the plain split-K comparison is diagnostic.

Its optional `--bench` reports both variants with 64 operations per captured HIP graph and ten interleaved AB/BA samples. Each `split_us` includes the reduction and fused activation when `silu=1`. Median timings avoid timing host submissions of isolated tiny kernels. Reused weights can stay in cache, so the existing full-model A/B remains necessary. The test option does not alter server dispatch.

Save the current working binaries before rebuilding. Use a new snapshot directory to isolate this candidate from the earlier draft-reservation work. The previous saved references remain available for older comparisons. Run this fish block with the usual model/request templates:

```fish
begin
    set -lx ROCM_PATH $HOME/opt/rocm-10.1
    set -lx HIP_PATH $ROCM_PATH
    set -lx LD_LIBRARY_PATH $ROCM_PATH/lib $LD_LIBRARY_PATH
    set -l before build-rocm-moe-before-hc-thin

    if test -x $before/reference/llama-server; and test -x $before/measure/llama-server
        echo "Vorherige Builds werden wiederverwendet: $before"
    else
        test ! -e $before
        and mkdir $before
        and cp -a build-rocm-moe-stream-reference/bin $before/reference
        and cp -a build-rocm-moe-stream-measure/bin $before/measure
    end
    and git pull --ff-only
    and cmake -S . -B build-rocm-moe-stream-reference -DGGML_HIP=ON -DGPU_TARGETS='gfx1100;gfx1101' -DLLAMA_MOE_MEASURE=OFF -DLLAMA_BUILD_TESTS=ON
    and cmake --build build-rocm-moe-stream-reference --target llama-server test-hip-mmf-thin -j28
    and cmake -S . -B build-rocm-moe-stream-measure -DGGML_HIP=ON -DGPU_TARGETS='gfx1100;gfx1101' -DLLAMA_MOE_MEASURE=ON
    and cmake --build build-rocm-moe-stream-measure --target llama-server -j28
    and ./build-rocm-moe-stream-reference/bin/test-hip-mmf-thin --backend ROCm0 --bench
    and ./build-rocm-moe-stream-reference/bin/test-hip-mmf-thin --backend ROCm1 --bench
    and python3 scripts/moe-measure/completion_diagnose.py --draft-max 0 \
        --baseline-reference $before/reference/llama-server
    and python3 scripts/moe-measure/completion_diagnose.py --draft-max 3 \
        --baseline-reference $before/reference/llama-server
    and python3 scripts/moe-measure/decode-ab.py --draft-widths 3 --profile \
        --baseline-reference $before/reference/llama-server \
        --baseline-measure $before/measure/llama-server
end
```

The corrected completion launcher loads each binary's own libraries. Check `/props` build IDs as well as hashes, recorded probabilities and DFlash counts. In the candidate GPU trace the eligible HC down chain should use `mul_mat_f<..., false, true>` plus `mmf_thin_reduce_f32`; the corresponding separate scale/SiLU launches should disappear. Compare uninstrumented decode and request time, target/draft reservations, per-device peaks and unchanged acceptance before accepting a performance claim. A slower fused production shape needs dispatch adjustment or removal, not a looser correctness threshold. The branch remains for review; no merge to `codex-compat` is made.

### Native test scheduler correction

Both HIP builds completed on the user's ROCm 10.1 installation. The first test then stopped before launching a kernel: its scheduler had only the selected GPU, whereas `ggml_backend_sched_new()` requires the CPU backend last. This was a test fixture error, not a numerical result.

The fixture now keeps one CPU fallback alive through all cases and uses `{selected GPU, CPU}`. It explicitly assigns the input and all graph nodes to the selected GPU, checks its operator support, and verifies placement after allocation. The fallback cannot silently turn this GPU comparison into a CPU test. Kernels, dispatch, tolerances and benchmark arithmetic are unchanged.

Local checks pass: a smoke test extracted from the fixture setup runs twelve CPU-backed variants with two computes each and checks the selected backend placement; all nineteen existing deferred scheduler tests also pass. The smoke test does not validate HIP execution. GPU numerical and performance results remain open.

The saved `build-rocm-moe-before-hc-thin` baseline remains valid. Rebuild only the test target and resume the interrupted sequence in fish, using the existing ROCm environment:

```fish
begin
    set -l before build-rocm-moe-before-hc-thin
    git pull --ff-only
    and cmake --build build-rocm-moe-stream-reference --target test-hip-mmf-thin -j28
    and ./build-rocm-moe-stream-reference/bin/test-hip-mmf-thin --backend ROCm0 --bench
    and ./build-rocm-moe-stream-reference/bin/test-hip-mmf-thin --backend ROCm1 --bench
    and python3 scripts/moe-measure/completion_diagnose.py --draft-max 0 \
        --baseline-reference $before/reference/llama-server
    and python3 scripts/moe-measure/completion_diagnose.py --draft-max 3 \
        --baseline-reference $before/reference/llama-server
    and python3 scripts/moe-measure/decode-ab.py --draft-widths 3 --profile \
        --baseline-reference $before/reference/llama-server \
        --baseline-measure $before/measure/llama-server
end
```

## 2026-11-03: HC hardware validation

Handoffs `moe-completion-diagnose-20261103-120223-407672`, `moe-completion-diagnose-20261103-120438-160202` and `moe-decode-ab-20261103-120626-194831` compare the saved `fa5789c` libraries against `3aaaa98`. Both numerical launchers now prefix the correct library directory; `/props` reports `b12054-fa5789c93` and `b12057-3aaaa9899`. Repository HEAD is `c26128a`, whose additional change fixes only the test scheduler. The identical server-executable SHA is expected for a change in shared libraries. The raw GPU trace independently identifies the new split-K kernel and reduction only in the candidate.

### Numerical results

Both draft-0 and draft-3 controls are complete. Within each setting, both repetitions and both builds have identical 128-token sequences and complete recorded top-32 probability arrays. Prefix replays at 0 and 32 also have identical recorded arrays. The greedy draft-3 requests actually speculate: all four generate 118 drafts and accept 87. All twelve performance requests have the same completion hash and generate 156 drafts with 74 accepted. This is a real cross-build comparison after correcting the launcher.

These results cover the reported top-32 values, not full-vocabulary raw logits. Draft 0 versus draft 3 is not itself numerically identical: 127 rows differ, with maximum shared-top logprob delta 1.4221649169921875. Those cross-mode differences are identical in baseline and candidate; the HC change introduces no recorded difference in either mode. Standalone `test-hip-mmf-thin --bench` output is not part of these handoffs, so no isolated timings for widths 5-8 are inferred from them.

### End-to-end results

The request, 15200/9600-MiB cache budgets, prompt length 5121 and completion length 128 are unchanged. Use the uninstrumented `01-reference` pair for throughput:

| Metric | Baseline | Candidate | Change |
| --- | ---: | ---: | ---: |
| Cold prefill tokens/s | 527.71 | 515.12 | -2.39% |
| Warm prefill tokens/s | 591.20 | 596.26 | +0.86% |
| Cold decode tokens/s | 23.35 | 24.31 | +4.14% |
| Warm decode tokens/s | 36.74 | 37.36 | +1.69% |
| Cold request seconds | 15.1757 | 15.1971 | +0.14% |
| Warm request seconds | 12.1476 | 12.0196 | -1.05% |

The warm decode difference is 57.56 ms across this completion. The larger cold decode difference is not attributable to HC alone. Prefill is outside the split-K dispatch and varies in both directions across the controls; one pair does not establish a prefill regression or a repeatable 4% decode gain. Instrumented phases are not additional uninstrumented repetitions.

### Production HC subgraph timings

In the warm trace there are 52 target verify forwards of four queries and one target forward of one query. All 5044 eligible HC down chains use split K in the candidate. Sections are matched in per-stream dispatch order, comparing old matmul/scale/SiLU against new partials/reduction. Spans include the gaps between their kernels:

| GPU | Sections | Baseline median | Candidate median | Span change |
| --- | ---: | ---: | ---: | ---: |
| RX 7900 XTX | 3120 | 36.48 us | 30.08 us | -17.54% |
| RX 7800 XT | 1924 | 40.761 us | 33.96 us | -16.69% |

The sum of these section spans falls from 202.874 to 166.720 ms, saving 36.154 ms across 128 output tokens. This workload spent about 5% of its profiled decode window in the old chain, so a small total improvement is consistent with the local result. Warm dispatches fall from 214602 to 209558, exactly one fewer per eligible chain. Whole-session dispatches fall from 537853 to 527575.

The pure matrix kernel improves on the XTX but is almost unchanged on the XT; the complete chain, including the fused epilogue and fewer launches, is the positive result on both cards. The selection is therefore kept for the tested production shape, without extending it from these data to more shapes or backends.

### Memory and remaining work

Traced process GPU allocation peaks are 21678.774 to 21678.759 MiB on the XTX and 14482.198 to 14484.689 MiB on the XT. The XT target compute high-water increases from 646.23 to 648.73 MiB; the XTX remains 676.03 MiB. Draft compute remains 18.10/110.00 MiB without late growth. The earlier approximately 1.05-GiB draft-reservation saving is largely preserved. Traced host allocation peak increases by 29.50 MiB. These process measurements include allocation rounding and driver-managed storage; they are not OS-wide memory figures. Allocation tables have no coverage warnings or unknown frees.

Warm expert H2D/D2D bytes remain zero, with no small-batch expert misses. Filtered to the 53 cold decode target graphs, expert H2D is 12.427 GiB on either build. The cache/transfer behavior is unchanged. Warm `hipStreamSynchronize` time falls from 2558.69 to 2514.00 ms; these intervals include GPU execution and cannot be treated as removable CPU overhead.

The greedy diagnostic reaches 60.08 to 62.60 tokens/s warm, with 87/118 drafts accepted (73.7%). The normal performance fixture accepts 74/156 (47.4%). Different sampling and token trajectories change verification work and routing, so those rates are not interchangeable hardware benchmarks. Improving the work per accepted token remains a larger question than another small HC epilogue.

One concrete next kernel candidate is expert grouping within a four-token verify. Its 2496 layer batches contain 99840 token/expert assignments but 69205 distinct layer-batch experts: median 40 assignments versus 28 experts, with 30.68% repeated assignments. Routed MMVQ consumes 353.27 ms in the warm trace, mostly IQ2_S, IQ4_NL and IQ3_XXS. In `mul_mat_vec_q_moe`, `threadIdx.y` selects a token and each warp computes its expert independently. Grouping matching experts across token/rank positions could reuse resident weight decoding while preserving each output's accumulation order. The count is not a measured DRAM-byte or tokens/s saving: hardware caches already service some repeated loads, and grouping has a cost. This is a candidate for a separate focused change; no grouped-kernel implementation or cache-policy change is included here.

Keep the current HC candidate for review. No further identical profiling run or dispatch change is required to document this result, and no merge to `codex-compat` is made.

## 2026-11-03: grouped-expert verify candidate and sampling comparison

The next candidate groups the four query columns of `MUL_MAT_ID` by physical expert slot on RDNA3 wave32. It supports the six routed formats in the production profile: IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS and Q2_0. Dispatch requires four queries, at most sixteen routed experts per query, K >= 256, M >= 128 and a single sample. Integer offsets must fit the kernel's address calculations. Other widths, types, architectures, and bias/scale fusion configurations retain the previous dispatch. Gate/Up GLU and the existing optional shared-expert fusion are supported. Dense matmuls, the one-token path, large-batch streaming, quantization of activations, cache contents, and admission policy are unchanged.

`mmvq_moe_group_ids` reads the current device slot IDs with their actual row stride. One 64-thread block groups matching IDs across queries, including matches at different top-K ranks. Repeated occurrences within one query get separate groups by occurrence number; no routed output is dropped. A prefix count compacts the descriptors. The fixed launch bound remains `4*used`, with an optional shared-expert block; unused blocks exit on the GPU. The graph does not depend on the number of unique experts, and there is no host readback or synchronization.

Each active block has four waves; each wave computes two output rows. A wave decodes a quantized weight chunk once and uses it for up to four query accumulators. Each query keeps the previous VDR, integer dot products, float scaling, K-loop order and lane reduction. Outputs are written directly to their original `(token, rank, row)` positions. The existing cache and staging tensors are read through their current pointers without new weight copies. Descriptors use the existing backend temporary pool: 984 payload bytes for ten routed experts, at most 1560 bytes for sixteen. This is not a measured allocation-peak claim; pool rounding and device register spills still need GPU measurement.

The native `test-hip-mmvq-moe` fixture compares the new path bitwise against the original dot functions and two-row, one-wave-per-token accumulation. Its reference omits unused bias/scale machinery. It covers all six formats, strided IDs, nonzero-offset physical banks, broadcast/per-expert activations, odd row tails, changed selections in reused buffers, all-unique IDs, cross-rank matches, duplicate IDs within queries, all queries using one expert, GLU variants, and a shared expert. Destination guards must remain untouched. Benchmarks use captured graphs and alternating order, with separate measurements of grouping, grouped multiplication and their combined cost; do not substitute the sum of isolated measurements for the combined measurement. Shapes K=2560/M=512 and K=512/M=2560 cover routed up/down work. The existing cache-view backend tests exercise automatic operator dispatch against CPU, including query widths one/four and the Q8_0 fallback. The model comparison then checks the actual old/new binaries and libraries, not the reduced native reference.

Local validation passes: 144000 bitwise comparisons of the extracted old/new dot functions across all six formats; 35 host barrier emulations of the actual grouping kernel for widths 1, 2, 7, 10 and 16; CPU CMake configuration/build and all sixteen cache-view backend cases; sixteen Python A/B-wrapper tests; targeted Python type checks, EditorConfig and `git diff --check`. These host emulations do not compile or execute HIP instructions. No HIP compiler or physical GPU is available here. The HIP build, native tests, numerical model comparison, acceptance, runtime, register spilling, and allocation peaks remain open until the hardware run. A slower production shape must be excluded or the candidate removed; no speedup is claimed yet.

The optional test-suite argument `decode-ab.py --compare-sampling` adds a separate uninstrumented A/B run after the ordinary custom-sampling run. It uses the [Swift quantization model card's usage settings](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF#usage), checked on 2026-11-03: temperature 1.0, top-p 0.95, top-k 20, min-p 0, presence penalty 0 and repetition penalty 1. The [DFlash2 evaluation](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2#evaluation) uses the same temperature/top-p/top-k and three drafts per four-token verification step.

The generated manufacturer request explicitly selects only `top_k`, `top_p`, `temperature`; it also disables DynaTemp, Top Sigma, DRY, XTC, typical sampling, Mirostat, adaptive sampling and frequency penalty. This prevents custom server sampler defaults from leaking into the comparison. The original JSON and Fish templates are never modified. The prompt, seed, token limit, reasoning/template settings, cache budgets, GPU placement and draft settings stay fixed. Both code versions use this same generated request; only their uninstrumented cold/warm phases are added, without a second host trace or GPU profile. The cross-sampling table compares the candidate with itself and records decode rate, request time, accepted/attempted drafts, acceptance, output count and hashes. Different texts across sampler configurations are expected. Rate changes include their effect on generated work, routing and speculative acceptance; they do not isolate CPU sampler overhead or establish answer quality from one prompt.

Each server phase now records `/props`. The suite saves the exact generated request, overrides and their source, original templates, binary metadata, and comparison JSON. `--attach` copies the native test logs with SHA256s into the same handoff archive. This is test tooling only; no model/backend flags, environment controls or cache systems are added.

For the next hardware run, start with the current working HC binaries still in `build-rocm-moe-stream-{reference,measure}/bin`. The helper saves both complete directories to the new `build-rocm-moe-before-expert-group` baseline once. Do not rebuild them before this first snapshot and do not reuse `build-rocm-moe-before-hc-thin` for this comparison. Run from the feature checkout:

```fish
git pull --ff-only
and fish scripts/moe-measure/run_expert_group.fish
```

The helper sets the existing ROCm 10.1 environment, configures both builds for gfx1100/gfx1101, builds with `-j28`, runs the focused native and cache-view tests on both cards, then the draft-3 greedy/prefix comparison. It stops before profiling if the recorded tokens or top-32 probabilities differ. On success it runs the usual draft-3 A/B with profiling plus the manufacturer-sampling comparison, and includes all four native logs in the final handoff. A native failure prints the last sixty log lines and stops; no unrelated tests or parameter sweep are run. Numerical diagnosis keeps its separate handoff as before. The feature branch remains for review; no merge to `codex-compat` is made.

### Benchmark SDK selection correction

The first hardware attempt stops at compilation, before any GPU test or benchmark. Both the test and `mmvq.cu` include `/opt/rocm/include/hip/hip_bf16.h` while using `~/opt/rocm-10.1/bin/amdclang++` and its Clang 24 resource headers. Missing OCML declarations therefore occur before the new kernel is compiled. The supplied ROCM_PATH/HIP_PATH variables point at the intended SDK, and the separate `build-rocm10` build succeeds. Its working configuration explicitly sets both `CMAKE_HIP_COMPILER=$ROCM_PATH/bin/amdclang++` and `CMAKE_PREFIX_PATH=$ROCM_PATH`; the first benchmark helper omitted these arguments.

The benchmark helper now sets the same compiler and package prefix explicitly, with Release mode, and gives native HIP compilations explicit `--rocm-path`, `--hip-path` and selected-SDK include options, preserving existing HIP flags and keeping repeated configuration idempotent. A scoped initial-cache file prepends the SDK to package search paths, removes the four stale HIP/BLAS package cache locations and prefers the selected SDK's package configs where present. Only the two benchmark build directories use this file; the normal build and inference kernels are unchanged. A syntax-only BF16-header check runs before the builds, using the selected compiler directly and no physical GPU.

Two local CMake regression tests pass: an existing cache with `/opt/rocm` package paths is redirected while preserving compiler flags and unrelated search prefixes, including an SDK path with spaces and a second configuration; a missing SDK header directory fails early. Python type checking, EditorConfig and `git diff --check` pass. There is still no local HIP SDK, so the native header check and corrected HIP build remain to be executed on the workstation. Rerun the same two-line command above; it reuses `build-rocm-moe-before-expert-group` and builds with `-j28`, without deleting a build directory or replacing the baseline.

The next attempt reveals that the child Fish process supplies `/opt/rocm` despite the parent shell's ROCM_PATH pointing at 10.1. Startup configuration is one possible source, not established from the workstation files. The helper now requires `~/opt/rocm-10.1` explicitly and has no environment-driven fallback to the old SDK. When a benchmark cache records a different compiler, `cmake --fresh` recreates its generated configuration with all required build options. After configuration the script checks HIP, the compiler path and instrumentation mode before building. The baseline snapshot and normal `build-rocm10` are retained. Five tests run the actual Fish script with mock compiler/build commands and cover a startup SDK override, the stale compiler, repeated invocation, preserved baseline, missing SDK and failed post-configuration checks. No HIP compilation or model execution is involved in these tests.

Resume with `git pull --ff-only` followed by `fish --no-config scripts/moe-measure/run_expert_group.fish`. The recovery uses CMake 3.24 or newer for `--fresh`; builds still use `-j28`.

## 2026-11-03: grouped-expert hardware results and sampling

The `moe-expert-group-check-20261103-155645` and `moe-decode-ab-20261103-155855-187602` handoffs compare the saved HC baseline `3aaaa9899` with candidate `8bafd739a`. The recorded build properties and binary-specific library paths identify different implementations. These results supersede the open hardware checks for the grouped candidate above.

### Numerical checks

All 240 native cases on gfx1100/gfx1101 have zero changed values and zero maximum absolute error, across six quantization formats and five routing patterns. The backend cache/GLU cases pass 16/16 on each GPU. At draft maximum 3, all four greedy generations have identical 128-token sequences and complete recorded top-32 probability arrays. The fixed-prefix next-token replays at 0 and 32 also match exactly. This checks the reported probabilities, not full-vocabulary raw logits.

All twelve custom-sampling performance requests produce content hash prefix `93595777` and accept 74/156 draft tokens. All four manufacturer-sampling requests produce hash prefix `cc6836d7` and accept 81/135 drafts. Each request has 5121 prompt tokens, 128 completion tokens and no prompt-cache hit. Different output text between sampling profiles is expected.

### Production timing and dispatch decision

Uninstrumented generation rates and warm request times are:

| Sampling | Build | Cold decode (tokens/s) | Warm decode (tokens/s) | Warm request (s) | Accepted/drafted |
| --- | --- | ---: | ---: | ---: | ---: |
| Custom | Baseline | 23.67 | 36.99 | 12.284 | 74/156 (47.4%) |
| Custom | Grouped candidate | 23.05 | 36.87 | 12.101 | 74/156 (47.4%) |
| Manufacturer | Baseline | 29.87 | 63.65 | 10.487 | 81/135 (60.0%) |
| Manufacturer | Grouped candidate | 32.25 | 61.88 | 10.605 | 81/135 (60.0%) |

The grouped path is active in the production GPU trace. The warm request adds 5086 selector launches, totaling 36.93 ms of GPU duration across both devices; their medians are 6.76 us on gfx1100 and 6.96 us on gfx1101. This is summed kernel work, not additive request-wall time. IQ4_NL matmul medians increase from 49.24 to 62.04 us on gfx1100 and from 62.48 to 80.04 us on gfx1101, before including selection. Other formats often save less than the selection cost. Baseline outliers distort summed durations, so those sums do not justify selective per-format activation.

The native performance fixture used K=2560/M=512 for gate/up and K=512/M=2560 for down, with a shared-expert case for gate/up. The production model instead has expert FFN width 640: K=2560/M=640 and K=640/M=2560. The native legacy reference also omits unused bias/scale machinery. These fixtures establish correctness for their tested shapes, but are not a matched production performance comparison. A future grouped candidate must correct that benchmark coverage before using it for dispatch decisions.

The trace shows no memory or transfer saving from grouping. Allocation peaks increase by about 15 KiB on gfx1100 and 9 KiB on gfx1101; expert H2D totals stay at 115.0606 GiB cold and 100.0683 GiB warm, with zero expert D2D bytes for both builds. Small-batch expert uploads are already avoided by cache hits in this warm workload. The large-prefill path is unchanged; the single A/B pair does not establish that its measured prefill variation is caused by grouping. The saved baseline's full CMake cache is not available to establish identical build settings.

The automatic grouped dispatch and its include are removed from `mmvq.cu`. That file is byte-identical to the HC baseline at `3c99b6d38bff6b04cb83c505207008665f998abe`. The experimental header remains reachable only from the native test, for review and possible future work. No runtime switch is added. The earlier cache, bounded staging, prefill placement, HC fusion, deterministic TopK and DFlash reservation changes remain in use. This experiment does not provide a demonstrated end-to-end decode improvement.

### Sampling comparison

On the same candidate, changing the request sampling profile raises warm decode from 36.87 to 61.88 tokens/s (+67.8%) and acceptance from 47.4% to 60.0% (+12.6 percentage points). Warm decode time decreases from 3444.648 to 2052.428 ms; whole-request wall time decreases from 12.1012 to 10.6045 s (-12.4%). The baseline also benefits, so the sampling gain does not depend on the grouped kernel.

The actual sampler traces confirm top-k 20, top-p 0.95 and temperature 1.0, with DynaTemp, DRY and Top Sigma disabled. Target backend sampling is off in both profiles. Server `/props` describes startup defaults rather than per-request overrides; the request bodies and execution logs verify the applied profiles. This single-prompt comparison changes generated text and routing, measures no answer quality, has no manufacturer-profile GPU trace, and does not isolate CPU sampler time or the contribution of individual samplers. Its rates must not be extrapolated to long contexts.

Replacing the entire custom CLI block requires only the following settings with this fork's defaults; the benchmark's explicit `top_k;top_p;temperature` chain is optional because the other stages are inactive by default:

```fish
    --temp 1.00 \
    --top-p 0.95 \
    --top-k 20 \
    --min-p 0.00 \
```

The comparison script leaves the user's normal sampling settings unchanged. The restoration is checked with byte comparison against the pre-group source, `git diff --check` and EditorConfig. No local HIP SDK or physical GPU is available, so there is no new local HIP build or GPU run for this restoration. It returns to the implementation already measured as the hardware baseline; another identical full profiling run is not required. The feature branch remains separate from `codex-compat`.

## 2026-11-03: DFlash2 sampling and placement benchmark

`draft-ab.py` compares four configurations on the same uninstrumented feature binary. It uses the manufacturer request sampling settings above and three draft tokens, with model, cache budgets, context, prompt, seed, output limit and target layer placement taken from the existing templates. The shared target/draft output head is pinned to ROCm0 in every variant, as explained below:

| Variant | Draft sampling | Draft devices |
| --- | --- | --- |
| greedy-split | Greedy, the current default | ROCm0,ROCm1 |
| prob-split | Probabilistic with rejection verification | ROCm0,ROCm1 |
| greedy-rocm0 | Greedy | ROCm0 |
| prob-rocm0 | Probabilistic with rejection verification | ROCm0 |

Two rounds run all four variants in forward and reverse order. Each server is fresh and receives one cold and one warm request: eight server starts and sixteen requests total. No profiler, host instrumentation or native kernel sweep is run. Cold means a fresh server/expert cache, not an empty OS page cache. Both source templates are copied into the handoff and remain unchanged. Draft options and their aliases are replaced only in generated launchers; explicit arguments prevent inherited draft-mode/device defaults from controlling the comparison. Child Fish processes skip startup configuration.

The report contains per-variant decode medians/ranges, request-wall medians, pooled accepted/drafted counts, absolute and relative decode changes, output lengths, hashes and repeat-hash equality. Different text between sampling modes at the same seed is expected and is not a numerical-equivalence failure. This measures performance and acceptance for one prompt, not distribution correctness or answer quality. Runs must retain the same prompt-token count and reach the requested output length; an early EOS is archived as an incomplete performance comparison. Missing DFlash timings, zero acceptance, a runtime build change, wrong observed draft weight placement or OOM stops the suite and retains the partial handoff. Cache budgets are not reduced to make a configuration fit.

Both requested draft devices and observed draft model buffer sizes are recorded. Placement checks isolate the draft allocation section from the target's section. These startup weight allocations are not peak-VRAM measurements. The server does not expose execution of the probabilistic branch in `/props`; the handoff records its explicit launch arguments and build identity, without claiming an independent runtime counter. Shared-library checksums, each runtime `/props`, generated launchers and the available CMake cache are archived. The selected binary's own library directory is prepended for every run.

From the feature checkout, run:

```fish
git pull --ff-only
and fish --no-config scripts/moe-measure/run_draft_ab.fish
```

The helper pins `~/opt/rocm-10.1`, configures only `build-rocm-moe-stream-reference` with the selected compiler/package paths and `LLAMA_MOE_MEASURE=OFF`, and builds only `llama-server` with `-j28`. Compiler changes use the same scoped CMake cache recovery as the previous helper. Saved baseline binaries, the measurement build and normal `build-rocm10` are untouched. The archive is `results/moe-draft-ab-...-handoff.tar.gz`. Optional benchmark arguments, such as `--rounds 1`, pass through the helper; defaults use two rounds.

Local validation covers the generated Fish launchers, actual Fish build-helper execution with mock build commands, alias overrides, unchanged templates and request fields, all eight executions in balanced order, placement/build/output-length failures and partial archive retention. Existing stream-suite tests, Python type checks, EditorConfig, Fish syntax and `git diff --check` pass. These tests launch no model. There is no local HIP SDK or physical GPU, so all four performance configurations and the probabilistic DFlash2 path still require the workstation run. No inference implementation or default setting changes in this preparation, and nothing is merged to `codex-compat`.

### First hardware run: shared output head on an excluded device

Handoff `moe-draft-ab-20261103-173134-612494` runs build `50dd19c05`. The first greedy/probabilistic split-device pair completes. Warm greedy decode is 64.2186 tokens/s with 81/135 drafts accepted (60.0%); probabilistic decode is 68.0298 tokens/s with 85/125 accepted (68.0%). This is +3.81 tokens/s, or +5.93%, from one pair. Each mode repeats its own completion hash between cold and warm; different hashes between the modes are expected. The second balanced round is missing, so these are preliminary observations, not medians or evidence of distribution equivalence.

The greedy-ROCm0 server then aborts during draft graph reservation, before any request. Its draft weights load successfully as 611.45 MiB on ROCm0 and its SWA KV reserves 31.88 MiB there. The fatal message is `pre-allocated tensor (output.weight) in a buffer (ROCm1) that cannot run the operation (NONE)`. No allocation failure is reported. DFlash borrows the target's missing output projection through `ctx_other`; the target head remains on ROCm1, while the single-device draft context initializes only ROCm0 and CPU backends. The initial benchmark's device switch did not account for this shared weight.

The corrected benchmark prepends the existing override `--override-tensor '^output[.](weight|scale|input_scale)$=ROCm0'` to all four generated launchers. It also gives that rule precedence in inherited `LLAMA_ARG_OVERRIDE_TENSOR` values while retaining their other rules. The loader uses the first matching override. This moves the target head and its optional scales onto ROCm0, where both draft configurations can share them. It neither creates a second head copy nor changes the scheduler, graph builder or weight arithmetic. Other target layer placement and cache budgets are retained. The original user's template and environment remain unchanged outside the benchmark child processes.

This is an explicit common-baseline change, recorded under `shared_head` in `draft-suite.json` and announced before requests. A fresh full four-variant run is required; its rates must not be combined with the first two measurements above as one controlled experiment. ROCm0 needs space for the relocated head and, in the single-device cases, the remaining draft allocations; there is still no automatic cache reduction or memory-fitting workaround. This is a benchmark configuration fix, not a general engine fix for borrowing weights from excluded devices. GPU startup, numerical behavior and performance of the corrected configuration remain to be validated on the workstation.

This correction changes only the benchmark and its documentation/tests. Reuse the existing uninstrumented `50dd19c05` binaries; no native rebuild is needed. Resume with `git pull --ff-only` followed by `python3 scripts/moe-measure/draft-ab.py`. The new report records the current script checkout separately from the unchanged runtime build identity. The full Fish helper remains available if a rebuild is needed later.

### Complete hardware comparison with the shared head on ROCm0

Handoff `moe-draft-ab-20261103-174716-916472` completes all eight server runs and sixteen requests. Script checkout is `8b1464e63`; every runtime reports `b12064-50dd19c05`, using the same saved binary and its own library directory. All requests process 5121 prompt tokens and emit 128 completion tokens without prompt-cache hits. The execution logs confirm the manufacturer sampler chain. The observed draft model allocations match the requested split or ROCm0-only placement. Target model allocations are consistently 3083.81 MiB on ROCm0 and 1341.49 MiB on ROCm1, consistent with moving the shared head from ROCm1 to ROCm0 in every variant.

| Variant | Cold decode median (tokens/s) | Warm decode median [min, max] (tokens/s) | Accepted/drafted per request | Warm request median (s) |
| --- | ---: | ---: | ---: | ---: |
| greedy-split | 31.44 | 69.59 [68.95, 70.22] | 81/135 (60.0%) | 10.9620 |
| prob-split | 35.22 | 79.19 [78.90, 79.48] | 85/125 (68.0%) | 10.3365 |
| greedy-rocm0 | 32.17 | 74.08 [73.39, 74.76] | 81/135 (60.0%) | 10.4000 |
| prob-rocm0 | 34.08 | 81.22 [78.43, 84.00] | 85/125 (68.0%) | 10.2849 |

Probabilistic drafting on split devices gains 9.60 warm tokens/s (+13.80%) over greedy-split, with an 8.0-percentage-point acceptance increase and 5.71% shorter whole-request wall time. Combining it with ROCm0-only draft placement gains 11.63 tokens/s (+16.71%) and 6.18% shorter whole-request time against the same control. The extra placement benefit within probabilistic mode is only 2.03 tokens/s (+2.56%) at the median and 51.6 ms of whole-request time. In the first round ROCm0-only is 0.47 tokens/s slower than prob-split; in the second it is 4.52 faster. Two samples with overlapping ranges do not establish that small additional benefit as repeatable. Cold timings vary more and do not show a consistent combined-placement advantage.

Every greedy request has content hash prefix `cc6836d7`; every probabilistic request has `6b6f99fc`. Thus each mode retains the same output text across cold/warm, both repetitions and both device placements. This is not a full-logit comparison or a distribution-correctness proof. Different texts between modes change the work and routing, so the throughput comparison includes more than a pure kernel-speed change. The result concerns one short-context prompt; no long-context rate or answer-quality conclusion follows. The independent effect of relocating the shared head is not measured, because it is a common control in this completed run.

The draft startup reservations are:

| Draft placement | GPU | Model weights (MiB) | KV (MiB) | Compute (MiB) | Sum (MiB) |
| --- | --- | ---: | ---: | ---: | ---: |
| Split | ROCm0 | 358.99 | 25.50 | 18.10 | 402.59 |
| Split | ROCm1 | 252.46 | 6.38 | 110.00 | 368.84 |
| ROCm0 only | ROCm0 | 611.45 | 31.88 | 110.10 | 753.43 |

These startup figures put about 350.84 MiB more draft storage on the XTX in the ROCm0-only case and remove about 368.84 MiB from the XT, with approximately 18 MiB less total draft reservation. They exclude the target/shared head, driver allocations, allocator rounding and any later high-water changes. There is no GPU allocation trace or measured process peak in this suite. Keeping the draft split leaves more XTX headroom for the existing MoE cache; no cache budget was changed in the comparison.

The recommended first real-workload trial is therefore probabilistic drafting with the split draft and the common ROCm0 head placement:

```fish
    --override-tensor '^output[.](weight|scale|input_scale)$=ROCm0' \
    --spec-draft-sampling probabilistic \
    --spec-draft-device ROCm0,ROCm1 \
    --spec-draft-n-max 3 \
```

The head rule must precede other matching tensor overrides, including inherited environment rules. ROCm0-only remains an optional tradeoff for maximum short-prompt decode rate, with greater XTX memory use and less certain incremental benefit. No further identical short-prompt suite is needed to record these results. Real-workload and long-context behavior, distribution correctness and process allocation peaks remain open. This entry changes documentation only; the normal defaults and inference code are unchanged, and the feature branch is not merged to `codex-compat`.

## Live decode trace and bounded miss-path changes

`live-decode-20261103-191505.tar.gz` contains about 30 seconds, including 180 complete target passes with four queries and five prefill passes (1024, 747, 1020, 490 and 1020 queries). The three small-query intervals span 16.11 seconds. Indexer launch dimensions imply roughly 23K-28K pooled context members, rather than establishing performance at 143K context. Without request logs, these are execution-shape observations, not accepted output-token counts or a throughput measurement.

Within those intervals, GPU wait-operation duration sums are 4.16 seconds on gfx1100 and 1.81 seconds on gfx1101. Recorded CPU-to-GPU copies sum to 0.97 and 1.03 seconds. Sparse attention including its combine kernel sums to 0.077 and 0.084 seconds. These durations overlap and are not additive speedup budgets. In particular, a wait without an overlapping recorded copy does not identify its CPU cause; host staging, admission, runtime scheduling and profiler overhead remain possible contributors.

The candidate reduces work in the existing miss path:

- The policy reuses its bounded CPU scratch vectors and retains a resident score until either token slice advances or that expert is observed. The original ranking, tie-breaks, hysteresis, pinning and sorted physical placement stay the same.
- Device misses upload only changed map entries. The policy reports the evicted logical keys and admitted keys after final slot placement. The host converts them to group-map indices, including invalidations of other layers.
- The packed I32 buffer contains a count and unique `(index, slot)` pairs. The existing upload stream transfers weights and the patch before releasing the existing signal wait. The existing lookup completion kernel applies every patch, synchronizes its block, then reads the selected slots. There is no additional kernel launch. Hits ignore stale patch contents; the null-patch fixture retains full-map uploads as a reference. Larger host-routed batches still refresh the full map through their existing path.
- After activation or a miss, the existing host worker yields while polling for at most one millisecond. Longer gaps retain the previous 10-microsecond sleep. Frequent misses can therefore use more CPU on the existing one worker per device. Request processing order and all GPU dependency waits stay the same; this tradeoff needs GPU A/B validation.

At most two map entries change per admitted expert. Three admissions therefore need at most 52 upload bytes, including the count, instead of a full group map. A group reserves one fixed 4100-byte patch buffer plus backend alignment. This is additional metadata VRAM, not a reduction in weight/KV storage or an increase in cache capacity. Resident-bank sizes, the malloc staging budget and attention/expert arithmetic are unchanged. The lookup gains one preallocated buffer input; its compute operations and their order remain fixed across batches. Only the existing measurement build reports `map_update_entries` and `map_update_bytes` alongside its plan record; no runtime switch or new cache is added.

Local validation:

- CPU builds with and without `LLAMA_MOE_MEASURE` and the policy fixture pass. The fixture checks 2000 mixed plans against an independent full-sort victim oracle and verifies that sparse changes reconstruct every layer map exactly.
- An additional host-only harness compared 24000 plans at each of 512, 2048 and 4096 slots with the parent `6cf4404` policy. All maps, fills, bypass lists and hit counts matched. In three alternating-order timing rounds, planner-only speedups were 1.21-1.27x, 1.23-1.45x and 1.26-1.47x respectively. These are coding-environment CPU results, not 7950X measurements or GPU/end-to-end gains.
- The CPU prefill/logit/checkpoint fixture passes with NMSE=0; GPU cache execution is explicitly skipped in that fixture. Python/Fish runner tests cover SDK selection, baseline preservation and identical generated production controls for both binaries.
- HIP compilation, the new GPU map-update cases, production logits/acceptance, CPU utilization, peak VRAM and end-to-end speed remain untested here because the ROCm SDK and both GPUs are unavailable. Vulkan execution was not available. Do not merge based on the host results alone.

Run once from the feature checkout, before manually rebuilding its existing reference/measurement binaries:

```fish
git pull --ff-only
and fish --no-config scripts/moe-measure/run_miss_handoff.fish
```

The runner first copies the current binaries and libraries to `build-rocm-moe-before-miss-handoff`, retaining that snapshot on repeat runs. It pins `$HOME/opt/rocm-10.1`, sets both compiler and prefix paths, checks the resulting cache and builds with `-j28`. GPU checks use only `test-moe-stream --lookup-only`: full-map and sparse-map fixtures at widths 1/4/8, cross-layer eviction, a nonzero group-map offset, 512 patches, mixed hits/misses, the last map cell and poisoned stale updates on a hit. The previous quantization/GEMM sweep is not run.

Greedy numerical diagnoses at draft maxima 0 and 3 gate the existing cold/warm A/B and profile run. The A/B uses manufacturer sampling, probabilistic drafting on both GPUs, a shared ROCm0 head and draft maximum 3 for both binaries. These controls affect only generated test files and are archived; original launchers, request content and cache budgets are preserved. Compare uninstrumented timings and matching output/acceptance first, then inspect the profiled waits and metadata sizes. An identical replay of the interactive live session is not required.


## 2026-11-04: Miss-handoff hardware results and verify projection pairs

Handoff `moe-decode-ab-20261104-195349-054826` tests `96aa0367b` on gfx1100 and gfx1101. The full-map and sparse-update native fixtures pass at widths 1, 4 and 8, including 512 changes, nonzero group-map offsets, cross-layer eviction and poisoned stale updates on a hit. The supplied draft-0 and draft-3 completion diagnoses report identical 128-token sequences and recorded top-probability rows, including fixed-prefix replays; all reported deltas are zero. All twelve performance requests have the same content hash (`6b6f99fc`) and accept 85 of 125 drafts (68.0%).

| Uninstrumented metric | Baseline | Candidate |
| --- | ---: | ---: |
| Cold decode (tokens/s) | 35.49 | 38.73 |
| Warm decode (tokens/s) | 79.45 | 79.24 |
| Cold prefill (tokens/s) | 516.94 | 511.12 |
| Warm prefill (tokens/s) | 580.80 | 583.21 |
| Cold request (s) | 13.4936 | 13.3072 |
| Warm request (s) | 10.4246 | 10.3909 |

This is one uninstrumented pair, not a repeatability estimate. Expert weight bytes are unchanged. The warm small-query batches are entirely resident on both GPUs: there is no miss upload or map patch to accelerate. Cold four-query CPU plan medians decrease from 54 to 35 us on ROCm0 and from 27 to 16 us on ROCm1, with matching hit/admission counts. A later interactive report of 45 tokens/s at 211K context is useful real-workload feedback, not an isolated A/B measurement.

The archive also exposes a baseline provenance problem: the saved reference runtime is `50dd19c05`, but its measurement/profile runtime is the older `8bafd739a`. Candidate phases all use `96aa0367b`. The uninstrumented comparison remains usable; differences between the two GPU profiles cannot be attributed only to the miss-handoff patch. `build_pair.py` now checks each executable with its own library directory before copying or reusing a baseline. The new runner also rejects comparing a saved baseline with the same runtime build as the candidate. Snapshots are published only after both copies retain the same checked runtime ID. The A/B controller independently checks `/props` before requests and rejects a phase whose runtime ID differs from its variant's reference. Runtime IDs do not prove a clean source tree or identical compiler options.

### Next candidate: two independent Q6_K projections

The candidate warm profile contains about 775 ms of summed matrix-kernel duration across the two GPUs, versus about 4.7 ms in MoE signal-wait nodes. These sums overlap other work and are not a whole-request speedup budget. Repeated Q8_1 quantizations and short matrix launches provide a bounded next experiment.

The new HIP fusion accepts two independent, contiguous Q6_K weight matrices with the same contiguous F32 matrix input and 2-4 query columns. It is restricted to RDNA3_0, K divisible by 256 in [256, 32768], at most 16384 output rows per projection, default precision and no matmul hints. Weight buffers must be weight buffers on the executing device; host, peer and meta buffers fall back. Up to three intervening VIEW/RESHAPE metadata nodes are allowed; no arithmetic is moved or skipped. Existing gate/up/GLU fusion takes precedence. Concurrent multi-stream graphs, overlapping memory, larger batches, other weight types and other backends retain their existing paths.

The two projections share one temporary Q8_1 quantization and one matrix launch. Each output row still uses the existing Q6_K VDR=2 dot function, one wave and the same reduction order. Both original outputs are written. For Q6_K QKV/Z weights, the Qwen4Exp HIP graph expands both projections before the convolution rollback copies. This keeps the sibling matmuls adjacent without changing the state-copy order or values. The ordering condition is independent of batch size. No GGML operation or reservation rule is added, but Z lives longer across the state copies, which can affect allocator reuse and must be checked in GPU compute-buffer/peak-VRAM measurements. There is no new persistent cache, weight copy, runtime option or reserved index tensor. This targets sibling projections such as the GDN QKV/Z inputs, rather than changing expert routing, attention, the shared output head or DFlash sampling. The intended savings are command/quantization overhead, not fewer weight bytes. No throughput gain is claimed before GPU measurement.

`test-hip-mmvq-pair` compares separate backend matmuls, automatic paired dispatch, an original one-wave reference and the new kernel bit for bit. Cases cover 2/3/4 queries, K padding, unequal/odd output dimensions, weight views with nonzero offsets, intervening metadata nodes, zero inputs, several exact activation scales, repeated execution and output guards. The isolated alternating-order GPU graph benchmark measures matrix execution only; it excludes quantization. The existing production A/B measures the complete requests, including quantization and graph management. Its candidate GPU profile must contain paired projections on both devices, so an inactive optimization is not reported as a gain.

Run from the feature checkout before rebuilding its existing binaries:

```fish
git pull --ff-only
and fish --no-config scripts/moe-measure/run_verify_pair.fish
```

The helper saves `build-rocm-moe-before-verify-pair`, pins `$HOME/opt/rocm-10.1` with explicit compiler/prefix paths, and builds reference and measurement servers with `-j28`. Only the new native pair fixture runs on both GPUs, followed by the greedy draft-3 numerical diagnosis and the manufacturer/probabilistic draft-3 A/B/profile suite. Original templates, cache budgets, sampling defaults and `build-rocm10` are untouched. Results are below `results/moe-verify-pair-check-...`; the completion and decode runs each retain their existing handoff archive. No identical interactive-session replay is required.

Local CPU build, cache-policy validation (2000 plans), prefill/logit/checkpoint validation (NMSE=0), all 68 Python tests including actual Fish runner fixtures, Fish syntax, Python type checks, EditorConfig and `git diff --check` pass. The CPU fixture explicitly skips GPU cache execution. The coding environment has no ROCm SDK or GPU: HIP compilation, native pair bitwise checks, production dispatch, DFlash acceptance, timing, VRAM high-water behavior and Vulkan execution remain open. Do not merge or assume the candidate is faster until the workstation results are available.

### Live miss-upload trace and batched host staging (2026-11-05)

`live-decode-20261105-192833.tar.gz` contains a complete 120.03-second collection. The kernel CSV has 3,494,724 lines including its header (1,158,064,728 bytes, SHA256 `249c12e1eb3d8a183957287fd206501b54369086592e8066e5c547ba52d82d72`). A first local extraction was incomplete; the figures here use the verified full file and all 3,494,723 valid dispatch records. The archive has no server/request logs or build identity. It does not establish accepted output tokens/s, exact expert transfer bytes, full process VRAM peak or the boundary of SSD restore.

The analysis isolates 853 complete target passes with four queries: 48 routers and 96 MoE matmuls per pass, with 30 layers on gfx1100 and 18 on gfx1101. Prefill and draft execution outside those passes are excluded from this table. These are sums divided by pass count, under the profiler, not uninstrumented latency predictions. Copy spans overlap wait spans and must not be added to them.

| Average per four-query target pass | gfx1100 | gfx1101 |
| --- | ---: | ---: |
| MoE signal-wait kernels | 27.526 ms | 10.178 ms |
| Recorded H2D copies in the target interval | 6.793 ms | 5.729 ms |
| MoE matrix kernels | 3.067 ms | 2.999 ms |
| Sparse attention plus combine | 0.421 ms | 0.513 ms |
| Lightning Indexer | 0.421 ms | 0.413 ms |
| QSA selection | 0.091 ms | 0.073 ms |

Within lookup windows, 20,327/25,590 on gfx1100 and 7,156/15,354 on gfx1101 contain recorded H2D transfers. These are proportions of layer requests with transfers, not expert miss rates. Transfer-free lookup windows have medians of 8.36/13.36 us. Windows with transfers have medians of 768.73/792.93 us. On gfx1100, gaps between the first and last copies, excluding the recorded DMA spans themselves, sum to about 16.90 ms per target pass. The source of these gaps is not uniquely identified: host memcpy, pool management, CPU scheduling, runtime and profiler effects can contribute.

Copy/API correlation identifies the existing per-device worker threads. Their full-window counts include 235,174 and 47,909 `hipEventRecord` calls, and 971,267 and 126,391 `hipEventQuery` calls respectively. Much of the time between their upload calls is outside the recorded HIP APIs. Batching removes repeated bookkeeping; it does not remove host weight reads or establish that all observed gaps are removable.

The candidate collects a small miss's existing weight ranges and its existing map patch into one ordered upload request. An optional callback in the process-local `ggml_moe_pipeline` contract submits it on the same HIP upload stream. The existing pool packs ranges into disjoint portions of a host segment, copies each portion directly to its original cache destination, then records one completion event for that segment. The event protects every portion until its DMA completes. The CPU still copies each source before enqueueing that range, allowing earlier DMA to run while later sources are staged. No GPU weight-scatter copy or extra device allocation is introduced.

Batch segments are at most 64 MiB and use the existing per-context pool budget (default 512 MiB). Individual oversized ranges use the existing chunk/copy behavior. Pool disable and tensor filters retain their existing meaning, including a mixture of staged and direct ranges. Bounds and destination device are checked before submission. The shared pool mutex protects allocation, submission and final event recording. The worker queues the original ready signal only after weights and map updates, as before. Cache-hit execution, admission policy, weight bytes, cache slots, attention arithmetic, graph layout and the large-batch prefill path are unchanged. Larger host slots can alter pin-allocation/reuse costs; cold and concurrent-input behavior still need GPU measurement.

Measurement builds retain per-range weight byte accounting with zero per-range enqueue time for a collected batch. The `admission_batch` record supplies the actual submission time once, including the map patch, plus request/range counts. `analyze.py` accounts for that time once without counting map metadata as expert weight bytes. There is no new runtime option or normal-build logging.

Local validation:

- CPU Release build of `test-moe-stream` and `test-llama-archs` passed. The instrumented `llama-moe-cache.cpp` also passed a separate C++17 syntax check.
- The production pool implementation passes a deferred-copy host harness under AddressSanitizer and UBSan: borrowed-source mutation, event-protected reuse and destruction, two streams, byte guards, overlapping writes, zero and oversized ranges, mixed filters, pin-allocation fallback and budget enforcement. Twelve small staged ranges require one event. This uses a simulated HIP runtime and is not a HIP build or GPU validation. LeakSanitizer is disabled because the tool sandbox blocks its `/proc` task inspection.
- Cache-policy tests passed, including the 2,000-plan victim oracle. The CPU prefill fixture passed with logit NMSE 0, checkpoints and warm-cache reset; GPU cache execution was skipped. Six analyzer and thirteen A/B-controller unit tests passed. Embedded Python in the runner parses; Fish execution itself is not available in this environment.

Hardware validation is pending. Run the prepared helper before rebuilding the existing reference/measurement binaries manually:

```fish
git pull --ff-only
and fish scripts/moe-measure/run_upload_batch.fish
```

The helper verifies and saves both existing runtimes to `build-rocm-moe-before-upload-batch`, pins `$HOME/opt/rocm-10.1` and builds with `-j28`. It runs focused native upload checks with a 1-MiB pool, an alternating-order upload benchmark with the 512-MiB pool, and the short lookup/signal checks on both GPUs. The byte fixture includes views, overlaps, guards, source mutation and reuse. Sparse-map lookup fixtures now exercise batching under real GPU graph waits for widths 1/4/8; full-map fixtures retain separate uploads as a reference. Greedy diagnoses at draft maxima 0 and 3 must match before the existing manufacturer/probabilistic draft-3 A/B/profile run. The helper checks that profiled device-miss backends actually submitted batches. Tests and benchmarks use only the existing pool settings, scoped to the helper process. Original launchers and `build-rocm10` are untouched.

The isolated upload benchmark includes host staging and stream completion but uses resident host test data. The existing short warm request has no expert misses and cannot prove a live decode gain. Use the native checks and uninstrumented cold/warm controls first; no exact reproduction of the interactive session is required. HIP compilation, real asynchronous dependencies, decode/verify numerical equivalence, end-to-end speed and allocation behavior remain open until the hardware results arrive. This candidate stays on `feature/moe-cache-prefill`; it is not merged into `codex-compat`.

### First gfx1100 upload result and incomplete lookup run (2026-11-06)

`upload-ROCm0.log` for `b12069-ea4fec24c` confirms native byte/guard/view/source-lifetime/reuse checks with the 1-MiB and 512-MiB pool settings. The alternating upload benchmark reports complete times of 69.000 -> 58.125 us (one expert), 188.875 -> 157.125 us (four), and 700.750 -> 586.000 us (sixteen). These are 15.8%, 16.8% and 16.4% time reductions in the isolated upload fixture. Its host data is generated before timing, so a cold filesystem cache is not part of that comparison. Actual mmap model access remains relevant to the later cold A/B request.

The runner then returned to the shell after printing the log tail. That output can only be attributed to its native-test failure branch, but the old branch replaced the actual child exit code with 1. The uploaded log ends at the third process's HIP device discovery. Buffered stdout lost the last test phase. It does not establish an OOM, GPU fault, assertion or a failure of the batched upload path. The first lookup fixture is width 1 with full-map, separate uploads; batching is only enabled in the later sparse-map fixtures. gfx1101, lookup numerics and end-to-end A/B are not validated by this log.

The test now flushes stdout immediately and records lookup initialization, each graph computation, upload-service flush, readback and teardown. The runner labels each of its three native commands, records its exit code before any log-tail commands, prints the failing backend/test/status and preserves that status on exit. These changes are confined to the test executable and helper. There is no inference, cache-policy, GPU-kernel or upload-algorithm change. The reported upload improvement still needs end-to-end validation.

The C++ test passes a local syntax check and the helper test's Python compiles. A regression case checks a failed lookup with exit 139 stops before completion diagnosis/A/B and retains the earlier upload successes and exact exit code. Fish is not installed locally, so execution of that regression case is skipped; HIP runtime validation remains a hardware task. A pre-existing CPU build cache references a GCC 13 OpenMP library absent from the current container, so a new full local link is not claimed for this test-output-only patch.

### Pinned-pool resize deadlock during fixed-prefix replay (2026-11-06)

The subsequent native gfx1100 lookup log passes both full-map/separate and sparse-map/batched fixtures at widths 1/4/8, graph replays, map readback and the 512-patch case (exit 0). It does not explain the first incomplete native run. The later completion diagnostic hangs in the candidate's second fixed-prefix replay: a 5153-token prompt reaches 5149 tokens and creates its last checkpoint, then its four-token tail does not finish. Draft maximum is zero. Both preceding repeated generations match the baseline token hash.

The sudo GDB attachment localizes the blocked upload worker to `hipHostFree -> ggml_rocm_malloc_stage_pool::release -> acquire -> copy_batch -> resolve`. The main thread waits in `hipStreamSynchronize` from scheduler graph execution. The other MoE worker is polling. This is a circular dependency: reclaiming an undersized idle pinned slot can invoke a device-wide wait while the device graph is waiting for the miss upload that this worker has not yet submitted. Completion of that slot's own copy event is insufficient. AMD documents the implicit device synchronization for [hipFreeHost](https://rocmdocs.amd.com/projects/HIP/en/latest/doxygen/html/group___memory.html). This is a synchronization failure, not a useful long-running benchmark; the trace does not indicate an OOM or a filesystem-cache delay.

The existing host stage pool now uses equal-sized slots of `min(64 MiB, configured limit)`, allocated on demand. Both individual copies and batches split at that bound. Acquiring a larger upload never frees or resizes a smaller pinned slot; slots are released only at pool destruction. Copy completion events still protect source lifetimes and bound reuse. The default 512-MiB limit permits up to eight 64-MiB host slots per backend context, without reserving all eight up front. Nonmultiples of the slot size can leave part of the configured limit unused. Small-only users can retain more pinned host RAM than before; this changes neither VRAM reservation nor the configured host-pool ceiling. No runtime option, additional cache, graph, expert admission rule or attention/matmul arithmetic is added or changed. Filters, disabled-pool behavior and the existing pin-allocation failure fallback are retained.

The host-runtime fixture now rejects a pinned free while a simulated graph waits for its upload. A small-upload sequence followed by a larger miss batch fails on the previous production pool at that exact guard, and passes on the fixed pool without another allocation or free. ASan/UBSan also pass the existing deferred-source, budget, filter, pageable fallback, overlapping-write, two-stream and event-batching checks, plus a range of 64 MiB + 17 bytes with source poisoning and destination guards. This is a host simulation, not proof of native HIP progress. No HIP SDK/GPU is available in the coding environment. Native compilation, the previously blocked fixed-prefix replay, DFlash verification and end-to-end timing remain hardware checks; no new performance result is claimed.

Retain `build-rocm-moe-before-upload-batch`; do not replace it with a candidate build. First rebuild only the reference `llama-server` with `-j28` and rerun `completion_diagnose.py --draft-max 0 --production-controls --baseline-reference build-rocm-moe-before-upload-batch/reference/llama-server`. Once that completes, `run_upload_batch.fish` retains the original baseline and performs the existing two-device native checks, numerical gates and A/B/profile run. The change remains on `feature/moe-cache-prefill`.

### Full upload-batch result and demand-sized slots (2026-11-06)

The workstation run `moe-upload-batch-check-20261106-190611-39726` compares runtime `0eaec2926` with `388ab3ff2`. All native upload and lookup tests exit 0 on gfx1100 and gfx1101. Draft-0 and draft-3 diagnoses complete, with matching repeated 128-token sequences and fixed-prefix replays at 0/32; all recorded top-32 logprob deltas are zero. Performance requests have identical text hashes and accept 85/125 draft tokens. This establishes correctness for these tests, but the uninstrumented candidate is slower: cold prefill 518.22 -> 503.60 tokens/s, cold decode 34.75 -> 34.26, warm prefill 603.67 -> 596.90 and warm decode 79.20 -> 75.59. Cold/warm request times grow 2.49%/1.71%. Do not report this candidate as a performance gain.

The full exports contain 440,673 valid kernel rows per variant, 2,810,190/2,027,260 HIP API rows and 169,964 copy rows per variant. Extraction verifies every member's byte length. Within the profiled warm request, the main thread makes 92 -> 40,344 `hipEventSynchronize` calls, whose cumulative API durations are 0.356 -> 1722.341 ms. These requests include prefill. Traced HSA host-allocation high water rises from 716.455 to 2213.205 MiB; this is not process RSS or GPU VRAM. The fixed-slot candidate allocates 29 stage slots of 64 MiB across the backend contexts. Warm small-query batches have no expert misses or batched uploads, so their lower decode rate cannot be attributed directly to miss batching. The approximate warm decode window alone has 84 -> 510 event synchronizations (0.036 -> 14.785 ms); its boundary is inferred from response timing. These API sums overlap GPU activity and are not additive speedup budgets or proof of a single cause for the complete throughput difference.

Batching itself still reduces native isolated completion time: for 16 experts, 695.625 -> 585.125 us on gfx1100 and 2082.000 -> 1818.500 us on gfx1101. Weight bytes and native copy counts remain unchanged. Across the small cold target batches, 1654 batches contain 23,155 ordered ranges. The profiled lookup-wait sum grows on gfx1100 and shrinks on gfx1101; the short warm workload is not a benchmark of this miss path.

The revised pool restores demand-sized allocation rounded to 64 KiB and best-fit reuse, retaining the existing budget, pin failure fallback and oldest-submission wait order. It never frees or resizes a slot during copy submission. When the budget cannot fit the requested size, it reuses an existing smaller completed slot, or waits for the oldest pending copy if none has completed. Both individual copies and batch submissions split into that slot's actual capacity, preserving source/destination offsets and list order. A partial range can continue in the next segment. Each segment keeps its own completion event; the existing final MoE ready signal remains after every weight and map upload. The 64-MiB maximum segment remains an upper bound, not a minimum allocation. There is no new pool, runtime flag, cache policy, graph reservation, device-wide synchronization or changed kernel arithmetic.

The production-source host fixture passes ASan/UBSan with bounded small-slot reuse, a batch larger than the available slot, partial ranges across filters and streams, source poisoning, overlapping writes and destination guards. Sixteen pending 17-byte transfers use 1 MiB without a host event wait; they no longer exhaust a 512-MiB pool after eight transfers. The earlier implementation fails the blocked-graph free guard; `388ab3ff2` fails the new demand-sized-allocation assertion. Native HIP progress, pool high water, copy pacing and uninstrumented throughput of this revision remain open until the next workstation run. Reuse `run_upload_batch.fish` and the original saved baseline; no new test matrix or cache-budget adjustment is needed.

### Demand-sized pool hardware result and initial miss-slot preparation (2026-11-06)

Run `moe-upload-batch-check-20261106-193104-49711` validates `b3a8c134d` against the same `0eaec2926` baseline. All six native upload/lookup commands exit 0 on gfx1100/gfx1101. Draft-0 and draft-3 diagnoses again match every recorded token and top-32 logprob row, including both repeated generations and replays at 0/32. All performance responses have identical content and 85/125 accepted drafts. Reference/measurement/profile runtime identities match within each variant. The uninstrumented cold decode rises 36.21 -> 36.79 tokens/s; warm decode falls 78.98 -> 78.17. Prefill rises 1.08%/0.81%, and cold/warm request time falls 1.20%/0.51%. These small differences in one pair do not establish a repeatable end-to-end gain.

Full CSV parsing covers 440,673 kernel rows per variant, 2,744,303/2,699,567 HIP API rows and 169,964/169,965 copy rows; all extracted file lengths match the archive. The earlier warm-event-wait regression is gone: baseline and candidate each make 92 main-thread `hipEventSynchronize` calls for the whole warm request (0.330/0.377 ms). Approximate decode windows each have 84 calls (0.044/0.043 ms). GPU allocation peaks are identical. Traced host-allocation peak is 699.705 -> 1196.517 MiB, lower than the fixed-slot variant's 2213.205 MiB but still about 497 MiB above this baseline. This remains HSA allocation accounting, not RSS or a PCIe-byte measurement.

All layer routing histograms, bank layouts, widths, miss flags and expert bytes match exactly. The candidate's upload workers record 1655 events for 23,156 copies, versus 23,155 events/copies on the baseline; one segmented range accounts for the additional copy. Repeated larger miss groups cause successively larger pinned slots to accumulate. The gfx1101 worker allocates four more slots during cold decode, taking 82.342 ms; the last pinned allocations on both workers finish during graph 15. On matching later miss requests (graph >= 30), aggregate host upload time falls 315.268 -> 298.379 ms on gfx1100 and 224.965 -> 195.551 ms on gfx1101. These are profiled host timings and not independent speedup budgets. The warm small-query path has no misses or batches and cannot measure miss-upload benefits. Native 16-expert completion times fall 699.125 -> 585.500 us and 2174.500 -> 1830.000 us respectively.

The next revision prepares one maximum-size segment in the existing host pool when a HIP MoE pipeline successfully initializes device lookup, before any model graph requests begin. Its size is `min(64 MiB, configured pool limit)` and counts against that same limit. An existing sufficient slot is retained. A full pool is neither evicted nor waited on during preparation. The prepared slot is shared with ordinary demand-sized allocations and retains the existing copy-event lifetime rules; it is not another pool or cache. Unsupported device lookup, disabled pooling and a nonempty optional tensor filter retain the previous demand-only behavior. Pin failure retains the existing pageable fallback. This moves the first large pin operation into initialization and gives increasing miss sizes an existing reusable segment, without reinstating uniform 64-MiB slots for small inputs. Concurrent activity can still require more slots within the same budget.

The production-source host test passes ASan/UBSan for idempotent preparation, increasing miss batches without further pin allocation/free under a simulated GPU wait, pinned-allocation failure, source poisoning and guards. Preparation of an already full pool is checked not to allocate or wait; existing small-slot, chunking, filter, two-stream and event-batching regressions still pass. HIP compilation, native startup/progress, achieved host peak and throughput of this preparation change remain workstation checks. No new flags, cache policy, device-memory allocation, graph change or altered kernel arithmetic is introduced. Retain the original baseline; another large matrix sweep is unnecessary.

### Compact DFlash2 score transfers and shared-expert overlap

The complete `live-decode-20261106-203720` export contains 4,897,320 kernel records, 3,937,668 HIP API records and 336,301 memory-copy records over 120.016 seconds. All five extracted file lengths match the archive. A steady decode window at seconds 15-55 contains 670 draft output-head calls and 670 large XTX-to-7800-XT peer copies. Median head execution is 604.327 us; median peer copy duration is 1873.161 us, summing to 1255.916 ms in that window. Their order, the following F32 row-gather shape and `build_dflash2_selector` identify the full-vocabulary input to the unary-score gather. CSV copy records do not contain byte counts; the model shape, rather than a profiler byte measurement, implies a 248320-by-4 F32 logit tensor.

For ROCm heads with native Top-K and F32 gather support, the graph now places both operations on the output weight's device. Only the selected IDs and unary scores need to cross to a separately placed selector. It uses the existing operators and preserves ranking, output transforms and selector arithmetic. Shared target heads and private draft heads use the same rule. Other backends, unsupported operations and output buffers without a concrete GPU device retain scheduler placement. The selector weights are not moved or duplicated.

The same decode window contains 4028.714 ms and 1866.072 ms of MoE signal waits on the XTX and 7800 XT. Their overlap with recorded worker H2D copies is 930.970 ms and 960.406 ms respectively. These are overlapping timeline measurements, not additive request-time savings. Neither worker performs a new pinned allocation in this window. Later collection intervals include second-scale outliers across unrelated kernels and copies; their cause cannot be identified from the GPU CSVs alone.

Qwen4Exp decode/verify graphs with at most eight tokens can now split the existing device lookup into publication and completion. Publication notifies the same admission worker once. The independent shared-expert branch runs next on the same compute stream while the existing upload stream prepares misses. Completion waits for ready weights, applies the same sparse map patches and produces the final slot indices before routed GEMMs. Its explicit dependencies include both publication and shared work. No second request is published. Each stage retains the existing process-local job and the same cache policy, maps, pinned pool, staging budget and weight kernels.

Overlap requires the native RDNA3 lookup and a shared branch whose operations are supported on that backend and whose weight leaves already use its default device buffer. It pins those operations to that backend. The split is selected when building the graph, independently of the batch's actual hit/miss pattern. LoRA, missing shared experts, incompatible weights/operations, large batches and legacy lookup paths retain complete lookups. The final routed-plus-shared addition has the same operand order. Two small I32 lookup tensors replace one; their sizes are bounded by the existing 256-selected-index limit. No full expert tensor, additional weight cache, runtime switch or conservative mask-reservation change is introduced.

`test-llama-archs --test-dflash-selector -s 42` constructs real Q8_0 selector weights with a shared target head. It independently checks the selected F32 values against the original logits, widths 1/2/4, F16/Q8_0 KV and rollback. With `--backend ROCm0` or `ROCm1` it places the selector on the other GPU and asserts that the actual unary gather runs on the head device. A single-position block has no candidate-score gather. `test-moe-stream --overlap-only` covers both map-update modes at widths 1/4/8, admissions, hits, cross-layer eviction and twelve capture/replay executions; it also checks exactly one notification per layer and graph. Native execution of these cases and actual performance remain GPU checks.

Local validation: the Release CPU build of `test-llama-archs` and `test-moe-stream` succeeds. The selector fixture passes both KV types with exact selected values, the MoE fallback fixture passes with logit NMSE 0 including checkpoint/reset, and all 27 CPU packet/padding cases pass (worst NMSE 7.17217121e-15). `git diff --check` and the repository's 163 model-naming checks pass. This does not execute the new HIP publication/completion kernels or establish native overlap, multi-GPU placement, Vulkan behavior or production DFlash acceptance.

Keep the current reference/measurement binaries before rebuilding. The following runner saves a separate matching baseline, configures ROCm 10.1 with explicit compiler/prefix paths, builds with `-j28`, runs only the targeted two-GPU tests, checks greedy draft-0/draft-3 equivalence, and collects the existing manufacturer/probabilistic draft-3 A/B profile:

```fish
git pull --ff-only
and fish --no-config scripts/moe-measure/run_selector_overlap.fish
```

The snapshot is `build-rocm-moe-before-selector-overlap`; older experiment snapshots are retained. Native test output is captured in per-test logs and included in the decode handoff. The runner rejects numerical differences and verifies that profiled split completions actually occur on two agents. Profiled timing is not substituted for uninstrumented A/B speed. No HIP SDK or GPU is available in the coding environment; neither a native build pass nor an end-to-end speedup is claimed here.

### Synthetic MoE handoff trace

```fish
git pull --ff-only
and python3 scripts/moe-measure/handoff_trace.py
```

The runner builds `test-moe-stream` in `build-rocm-moe-stream-measure` with `-j28` and the SDK in `~/opt/rocm-10.1`. `--build-dir` selects a separate build if the existing CMake cache uses another compiler. The runner needs `rocprofv3` from that SDK and both RDNA3 devices.

The fixture runs one four-token Verify-shaped layer with the production HIP service, admission policy, split lookup and pinned stage pool. Two alternating sets of 28 selected experts produce exactly 1, 3 or 8 misses, with 64 measured rounds per case and per GPU. The IQ3_S gate/up and IQ4_NL down banks use 2560/640 dimensions and scattered weight ranges. A separate Q8_0 shared FFN provides independent GPU work before the wait. The fixture uses synthetic routing and resident host payloads. It loads no model and opens no server socket.

`report.json` contains medians, p95 and per-round data for host observation, policy, range construction, pool acquisition and slot wait, RAM staging, HIP API calls, H2D transfers and the GPU gap after shared work. The ready API brackets the clock offset. A negative publication-end-to-observation estimate is possible when the CPU sees the notification before the publishing kernel exits. The GPU gap includes scheduling time. When visible, the stream-wait kernel is reported separately. Copy time within the gap uses the union of trace intervals, so overlapping copy and wait times should not be added. Weight transfers must correlate with every expected upload. The tiny map patch's API call is required and its device copy is marked when visible.

The runner prints the Handoff archive path after both profiles. It records missing trace data as an incomplete result and bounds each profiled process to 120 seconds. The fixture isolates the handoff, so its timings do not establish production throughput or the cost of searching a full multi-layer cache.

### GDN convolution history for Verify width four

On RDNA3 the matching F32 graph packs the convolution input and writes all four rollback snapshots in a single kernel. The fusion checks the input strides, distinct cache ranges and uses of each intermediate snapshot. Other shapes retain the original operations. The `SSM_CONV_ROLLBACK` backend test compares the packed input and the whole cache against the CPU, including a live-intermediate and a single-token case. Both RDNA3 cards passed all three cases on the workstation. The isolated traces contain `ssm_conv_rollback_f32` with fusion enabled. The single end-to-end pair moved warm decode from 83.35 to 85.15 tokens/s with equal outputs and draft counts. The repeated comparison below controls build settings and run order.

### GDN, upload consolidation and cache budget experiments

Run from the repository with ROCm 10.1 in `~/opt/rocm-10.1`. The runners build with `-j28` and write separate Handoff archives under `results/`.

```fish
git pull --ff-only
python3 scripts/moe-measure/gdn_ab.py
python3 scripts/moe-measure/handoff_trace.py --compact-ab
python3 scripts/moe-measure/cache_replay.py
```

- **GDN throughput.** The runner builds `84f8054` and `271f296` with the same compiler and CMake options in an isolated worktree. It snapshots their complete runtime directories and reuses the pair on later runs. The first pair warms the model's filesystem pages and is excluded from the statistics. Four measured pairs alternate A/B and B/A, with a fresh server and both requests per variant. The report requires equal completion hashes and DFlash counters and includes paired deltas and their ranges. `--pairs 2` is available for a shorter run. This uses `moe-server-reference.fish`, `moe-first-request.json` and a free port 8080.
- **H2D consolidation.** The existing Verify-width-four fixture alternates separate uploads and one packed H2D transfer followed by a scatter kernel. The fixture allocates about 18 MiB of GPU scratch and uses the existing pinned host pool. Both variants write the same weights and sparse map update before the normal ready signal. The fixture checks slot indices, map contents and all resident weight bytes before measuring each variant. It records p50/p95 for the whole graph over 64 rounds per path and miss count (1, 3, 8) on both GPUs, without profiler interception. This path is only callable from the measurement fixture.
- **Cache replay.** The runner captures a single request of up to 768 completion tokens with `moe-server-measure.fish` and the existing seeded request. It retains startup and prefill history and scores small device-lookup graphs after the last large prefill batch. The executable replays the existing C++ policy and checks every recorded baseline plan before comparing slot counts. It tests shifting up to 256 MiB between two groups on ROCm1 within the measured bank budget and with the captured prefill placement. The first half selects a candidate and the second half reports its miss bytes and p95 bytes per graph. Replay keeps the routing fixed and estimates weight traffic. Live cache placement remains a separate experiment.

### Verify tail rollback at long context

Run from the feature checkout with the existing `moe-server-reference.fish`, `moe-first-request.json` and a free port 8080.

```fish
git pull --ff-only
and python3 scripts/moe-measure/rollback_ab.py --jobs 28
```

The runner builds the two fixed revisions against ROCm 10.1 in a separate worktree. It uses the manufacturer sampling preset and tests 15600/11300 MiB and 7800/5650 MiB with fresh servers. One unscored prefill creates a temporary slot snapshot that includes target and draft state. Each measured server restores that same snapshot and must reuse at least 95% of its tokens. The default repeats the existing technical prompt to exercise long-context bookkeeping. Use `--request path/to/long-chat.json --repeat-prefix 1` for a recorded chat request. Increase `--pairs` for alternating repeat runs.

The report compares only equal completions, prompt reuse and Verify counters within each cache budget. Benchmark builds time the target and draft trim calls after Verify. Decode throughput includes the later graph input and QSA layout work. The handoff contains the summaries and server logs. The temporary snapshot is stored separately and removed after the run.

### Upstream merge check

Run on the merge branch with the existing `moe-server-reference.fish` and `moe-first-request.json`. Port 8080 must be free.

```fish
python3 scripts/moe-measure/upstream_ab.py --rocm "$ROCM_PATH" --jobs 28
```

The runner uses the tested 15600/10800 MiB cache budget for both builds. It measures two pairs in alternating order with production sampling and DFlash2, once with cold and warm expert caches and once with a restored long prefix. It creates the long prefix once and restores the same slot in each run. Each variant also answers a short greedy task with a known result.

The handoff keeps the timings, draft counts, actual responses and runtime logs. The report marks changes in the generated work and flags a throughput loss above 10% in both pairs. Inspect the responses and draft acceptance before approving the merge.

### Upstream compute-buffer borrowing

Upstream can keep additional experts in the unused part of the compute buffer
between small decoder graphs. This depends on the larger prefill graph having
room for full host-expert copies. The fork's streaming prefill instead uses
persistent banks and bounded staging, also sharing compute buffers between the
target and draft contexts. Borrowing is enabled for compatible non-streaming
contexts. A context with streaming groups retains the existing bank layout and
target/draft buffer sharing. For a borrowed group, lookups use the current graph's
banks and invalidate their residency when a graph or scheduler can overwrite them.

The merge check includes the upstream MoE cache borrowing test and BF16 GDN/SSM
operator tests on both discrete ROCm devices. The F32 RDNA3 chunked GDN path
continues to handle the original model and keeps its sequential rollback tail.

### DFlash2 diagnostic batch

Run with a completed short A/B directory and its saved runtime builds. Port 8080 must be free.

```fish
python3 scripts/moe-measure/spec_verify_batch.py --source-run results/upstream-ab-20261220-160411-973434
```

The batch verifies both native completions and records draft and target probabilities for every verify round. It locates the first change in proposals or acceptance while the committed prefix still matches. Candidate replays retain the earlier candidate proposals and check the verify history before substituting baseline target features, then baseline injected K/V as well. The batch also compares the grouped target features across extraction layers and samples tensors from both graphs. It runs up to eight short requests with the original build pair and sampling settings.

The handoff keeps the per-step controls, probability traces, tensor samples, and server logs. When the draft tensor callbacks perturb the reference control, the batch retries with a plain feature tape. A failed replay still leaves a handoff and the independent target traces. The large feature and K/V tapes are temporary.

Use the directory from that diagnostic batch to find which target features affect the verify decision.

```fish
python3 scripts/moe-measure/spec_verify_batch.py --isolate-features results/moe-spec-batch-20261222-125837-169157
```

This mode reuses the recorded native verify histories and captures one reference tape. It compares all reference features, just the rows available before the first draft, just later verify rows, and the earlier and later extraction layers within the rows available before the first draft. The control confirms that reading the tape with an empty selection reproduces the candidate. The report lists the layers and row counts replayed by each case.
