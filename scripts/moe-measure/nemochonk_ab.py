#!/usr/bin/env python3
"""NemoChonk Codex migration: isolated ROCm runs, evidence and handoff."""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import struct
import subprocess
import sys
import tarfile
import threading
import time
import urllib.error
import urllib.request
import zlib

from rocm_build import ROOT, SDK, build_targets, rocm_env

REPO = "ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF"
PREFIX = "NemoChonk-Nano-95B-A7B-Preview"
TEMPLATE = ROOT / "models/templates/llama-cpp-nemochonk-based-codex.jinja"
QUANTS = ("IQ3_S", "IQ3_XXS")
TESTS = ("test-nemochonk-codex-template", "test-qwen38-codex-template",
         "test-responses", "test-prompt-cache-ssd", "test-arg-parser", "test-nemochonk-indexer")
TOOLS = [{"type": "function", "name": "read_note", "description": "Read a note",
          "parameters": {"type": "object", "properties": {"name": {"type": "string"}},
                         "required": ["name"]}}]
FIXTURE = """Design notes for a C++ build system: each stage has an explicit dependency.
A cache key includes the source version, operation, input shape and precision.
Verify failure handling with deterministic tests. Preserve the measured timings.
The test environment has two accelerators linked over PCIe. Check each device's
peak memory and ensure that reload does not silently change the configuration.
"""


@dataclasses.dataclass(frozen=True)
class Case:
    quant: str
    context: int
    draft: int
    placement: str
    workload: str = "bench"
    indexer_tile: int = 0
    indexer_backend_tile: int | None = None
    sparse_min_kv: int | None = None
    ubatch: int | None = None
    opt_variant: str | None = None

    @property
    def label(self):
        label = f"{self.quant}-{self.context}-mtp{self.draft}-{self.placement}-{self.workload}"
        if self.indexer_backend_tile:
            label += f"-idxf{self.indexer_backend_tile}"
        elif self.indexer_tile:
            label += f"-idx{self.indexer_tile}"
        if self.indexer_backend_tile is None and self.sparse_min_kv is None:
            label += "-auto"
        elif self.sparse_min_kv is None:
            label += "-spauto"
        elif self.sparse_min_kv:
            label += f"-sp{self.sparse_min_kv}"
        if self.ubatch is not None:
            label += f"-ub{self.ubatch}"
        if self.opt_variant:
            label += "-" + self.opt_variant
        return label


def say(message):
    print(f"[{dt.datetime.now():%H:%M:%S}] {message}", flush=True)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()


def lcp(left, right):
    for i, (a, b) in enumerate(zip(left, right)):
        if a != b:
            return i
    return min(len(left), len(right))


def make_plan(args):
    chosen = args.quant or list(QUANTS)
    phases = ("quick", "matrix", "compat", "long", "ssd", "vision") if args.phase == "all" else (args.phase,)
    cases = []
    for phase in phases:
        default = "resident" if phase in ("quick", "matrix") else "cache"
        placement = default if args.placement == "auto" else args.placement
        if phase in ("quick", "matrix"):
            drafts = (0, 3) if phase == "quick" else tuple(args.draft_lengths)
            cases.extend(Case(q, args.short_context, d, placement) for q in chosen for d in drafts)
        elif phase == "long":
            quant = args.quant[0] if args.quant else "IQ3_XXS"
            cases.extend(Case(quant, c, args.long_draft, placement, "long") for c in args.contexts)
        elif phase == "tune":
            cases.extend(Case(args.quant[0] if args.quant else "IQ3_XXS", args.short_context,
                              args.long_draft, placement, "tune", ubatch=ub)
                         for ub in sorted(set(args.tune_ubatches)))
        elif phase == "optimize":
            cases.extend(Case(args.quant[0] if args.quant else "IQ3_XXS", args.short_context,
                              args.long_draft, placement, "optimize", opt_variant=variant)
                         for variant in ("baseline", "fusion", "lowbit"))
        elif phase == "gdp":
            cases.extend(Case(args.quant[0] if args.quant else "IQ3_XXS", args.short_context,
                              args.long_draft, placement, "gdp", opt_variant=variant)
                         for variant in ("gdp-baseline", "gdp-candidate"))
        elif phase == "native-gdp":
            cases.extend(Case(args.quant[0] if args.quant else "IQ3_XXS", args.short_context,
                              args.long_draft, placement, "native-gdp", opt_variant=variant)
                         for variant in ("native-gdp-baseline", "native-gdp-candidate"))
        elif phase == "vision":
            cases.append(Case(args.quant[0] if args.quant else "IQ3_XXS", args.short_context,
                              args.long_draft, placement, "vision"))
        elif phase in ("compat", "ssd", "profile", "accept"):
            cases.append(Case(args.quant[0] if args.quant else "IQ3_XXS", args.short_context,
                              args.long_draft, placement, phase))
    if args.kernel_ab:
        # Exactly two cases per workload, not a Cartesian product.
        cases = [dataclasses.replace(c, indexer_backend_tile=tile, sparse_min_kv=sparse)
                 for c in cases for tile, sparse in ((0, 0), (32, 16384))]
    elif args.indexer_backend_tiles is not None:
        cases = [dataclasses.replace(c, indexer_backend_tile=tile, sparse_min_kv=args.sparse_min_kv or 0)
                 for c in cases for tile in args.indexer_backend_tiles]
    elif args.indexer_tiles is not None:
        cases = [dataclasses.replace(c, indexer_tile=tile, indexer_backend_tile=0, sparse_min_kv=args.sparse_min_kv or 0)
                 for c in cases for tile in args.indexer_tiles]
    elif args.sparse_min_kv is not None:
        cases = [dataclasses.replace(c, sparse_min_kv=args.sparse_min_kv) for c in cases]
    return [c for c in dict.fromkeys(cases) if not args.case or args.case in c.label]


def kernel_env(case):
    values = {"LLAMA_NEMO_INDEXER_TILE": case.indexer_tile,
              "LLAMA_NEMO_INDEXER_BACKEND_TILE": case.indexer_backend_tile,
              "LLAMA_NEMO_SPARSE_MIN_KV": case.sparse_min_kv}
    if case.workload == "native-gdp":
        # Candidate exercises actual automatic layout and launch geometry.
        values.update(GGML_HIP_NEMO_FUSIONS=1, GGML_HIP_MMB_LOWBIT=1,
                      LLAMA_NEMO_NATIVE_GDP=0 if case.opt_variant == "native-gdp-baseline" else None,
                      GGML_HIP_NEMO_GDP=0,
                      GGML_HIP_NEMO_GDP_COLS=None, GGML_HIP_NEMO_GDP_WARPS=None)
    elif case.workload == "gdp":
        # Isolate GDP; the already validated production optimizations stay on.
        values.update(GGML_HIP_NEMO_FUSIONS=1, GGML_HIP_MMB_LOWBIT=1,
                      LLAMA_NEMO_NATIVE_GDP=0, GGML_HIP_NEMO_GDP=int(case.opt_variant == "gdp-candidate"),
                      GGML_HIP_NEMO_GDP_COLS=4, GGML_HIP_NEMO_GDP_WARPS=0)
    elif case.opt_variant:
        values.update(GGML_HIP_NEMO_FUSIONS=int(case.opt_variant != "baseline"),
                      GGML_HIP_MMB_LOWBIT=int(case.opt_variant == "lowbit"),
                      LLAMA_NEMO_NATIVE_GDP=0, GGML_HIP_NEMO_GDP=0)
    return {key: None if value is None else str(value) for key, value in values.items()}


class HTTP:
    def __init__(self, port, timeout, folder):
        self.base = f"http://127.0.0.1:{port}"
        self.timeout = timeout
        self.folder = folder

    def request(self, name, endpoint, payload=None, stream=False):
        if payload is not None:
            write_json(self.folder / f"{name}-request.json", payload)
        req = urllib.request.Request(self.base + endpoint, None if payload is None else json.dumps(payload).encode(),
                                     {"Content-Type": "application/json"})
        # Keep host clock observations with the request. rocprof's epoch is
        # not assumed to be the Python monotonic clock; the raw timestamps
        # allow offline validation/alignment against the profiler records.
        def clocks():
            result = {"monotonic_ns": time.monotonic_ns(), "realtime_ns": time.time_ns()}
            if hasattr(time, "CLOCK_MONOTONIC_RAW"):
                result["monotonic_raw_ns"] = time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)
            return result
        begin_clocks = clocks()
        start = time.monotonic()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as response:
                if stream:
                    events, first = [], None
                    event_name = ""
                    with (self.folder / f"{name}.sse").open("wb") as target:
                        for raw in response:
                            target.write(raw)
                            target.flush()
                            line = raw.decode("utf-8").strip()
                            if line.startswith("event:"):
                                event_name = line[6:].strip()
                            elif line.startswith("data:") and line[5:].strip() != "[DONE]":
                                value = json.loads(line[5:])
                                if event_name.endswith(".delta") and first is None:
                                    first = time.monotonic() - start
                                events.append({"event": event_name, "data": value})
                    final = [e for e in events if e["event"] in ("response.completed", "response.incomplete", "response.failed")]
                    if len(final) != 1:
                        raise ValueError(f"{name}: expected exactly one terminal Responses event, got {len(final)}")
                    data = final[0]["data"]
                    data = dict(data.get("response", data), timings=data.get("timings", {}))
                    data["_event"] = final[0]["event"]
                    data["_first_delta_s"] = first
                    data["_output_item_events"] = [e for e in events if e["event"] in ("response.output_item.added", "response.output_item.done")]
                else:
                    data = json.load(response)
        except urllib.error.HTTPError as error:
            (self.folder / f"{name}-http-error.txt").write_bytes(error.read())
            raise RuntimeError(f"{name}: HTTP {error.code}") from error
        data["_wall_s"] = time.monotonic() - start
        data["_host_clock_window"] = {"start": begin_clocks, "end": clocks()}
        write_json(self.folder / f"{name}-response.json", data)
        return data


def port_open(port):
    with socket.socket() as sock:
        sock.settimeout(.3)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def memory_sample():
    result = {"time": time.time(), "gpus": {}}
    for dev in Path("/sys/class/drm").glob("card[0-9]*/device"):
        try:
            total = int((dev / "mem_info_vram_total").read_text())
            used = int((dev / "mem_info_vram_used").read_text())
            gpu = result["gpus"][dev.resolve().name] = {"total": total, "used": used}
            for field in ("gtt_total", "gtt_used"):
                try:
                    gpu[field] = int((dev / f"mem_info_{field}").read_text())
                except (OSError, ValueError):
                    pass
        except (OSError, ValueError):
            pass
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, _, value = line.partition(":")
            if key in ("MemAvailable", "MemTotal", "SwapFree"):
                result[key] = int(value.split()[0]) * 1024
    except (OSError, ValueError):
        pass
    return result


@contextlib.contextmanager
def server(command, env, folder, args, suffix=""):
    if port_open(args.port):
        raise RuntimeError(f"Port {args.port} already in use; stop your other server first")
    folder.mkdir(parents=True, exist_ok=True)
    write_json(folder / f"launch{suffix}.json", {"argv": command, "env": {
        key: env[key] for key in ("ROCM_PATH", "HIP_VISIBLE_DEVICES", "GGML_ROCM_MALLOC_STAGE_POOL",
                                   "GGML_ROCM_MALLOC_STAGE_POOL_MIB", "LLAMA_MOE_CACHE_TRACE", "LLAMA_NEMO_INDEXER_TILE", "LLAMA_NEMO_INDEXER_BACKEND_TILE", "LLAMA_NEMO_SPARSE_MIN_KV",
                                   "LLAMA_MOE_CACHE_IN_GRAPH", "HSA_ENABLE_SDMA", "HSA_ENABLE_PEER_SDMA",
                                   "GGML_CUDA_DISABLE_GRAPHS", "GGML_CUDA_DISABLE_FUSION",
                                   "GGML_HIP_NEMO_FUSIONS", "GGML_HIP_MMB_LOWBIT", "GGML_HIP_NEMO_GDP",
                                   "GGML_HIP_NEMO_GDP_COLS", "GGML_HIP_NEMO_GDP_WARPS", "LLAMA_NEMO_NATIVE_GDP") if key in env}})
    stop = threading.Event()
    tune_limits = args.tune_reserve if args.phase == "tune" else {}
    initial = memory_sample()
    if any(pci not in initial["gpus"] for pci in tune_limits):
        raise RuntimeError("tune PCI address not found in AMD driver memory counters")
    write_json(folder / f"memory-start{suffix}.json", initial)
    proc = None
    with (folder / f"memory{suffix}.jsonl").open("w") as memory:
        def monitor():
            consecutive = 0
            while not stop.is_set():
                sample = memory_sample()
                memory.write(json.dumps(sample) + "\n")
                memory.flush()
                if tune_limits and proc is not None and proc.poll() is None:
                    reasons = []
                    for pci, reserve in tune_limits.items():
                        g = sample["gpus"].get(pci)
                        if not g:
                            continue
                        free = (g["total"] - g["used"]) / (1024**2)
                        growth = (g.get("gtt_used", 0) - initial["gpus"][pci].get("gtt_used", 0)) / (1024**2)
                        if free < max(128, reserve/2) or growth > 1024:
                            reasons.append({"pci":pci, "free_mib":free, "gtt_growth_mib":growth})
                    consecutive = consecutive + 1 if reasons else 0
                    if consecutive >= 2:
                        write_json(folder / "tune-guard.json", {"reason":"sustained driver memory pressure", "devices":reasons})
                        with contextlib.suppress(ProcessLookupError):
                            os.killpg(proc.pid, signal.SIGTERM)
                        return
                stop.wait(.5)
        thread = threading.Thread(target=monitor, daemon=True)
        thread.start()
        try:
            with (folder / f"server{suffix}.log").open("wb") as log:
                proc = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                                        start_new_session=True)
                deadline = time.monotonic() + args.startup_timeout
                while time.monotonic() < deadline:
                    if proc.poll() is not None:
                        raise RuntimeError(f"llama-server exited {proc.returncode}; see server log")
                    try:
                        with urllib.request.urlopen(f"http://127.0.0.1:{args.port}/health", timeout=2) as res:
                            if json.load(res).get("status") == "ok":
                                break
                    except (OSError, ValueError):
                        pass
                    time.sleep(.5)
                else:
                    raise TimeoutError("llama-server did not become ready")
                yield HTTP(args.port, args.timeout, folder)
        finally:
            if proc is not None:
                # The profiler may have spawned llama-server. Terminate only our process group.
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGINT if command[0].endswith("rocprofv3") else signal.SIGTERM)
                try:
                    proc.wait(timeout=45)
                except subprocess.TimeoutExpired:
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
            stop.set()
            thread.join(2)


def model_path(args, case):
    return args.models_dir / f"{PREFIX}-GSQ-RCO-{case.quant}.gguf"


def command_for(args, case, binary, cache_dir):
    model_args = (["-m", str(model_path(args, case))] if args.models_dir
                  else ["-hf", f"{args.hf_repo}:{case.quant}"])
    cmd = [str(binary), *model_args, "--alias", "llama-cpp",
           "--device", args.devices, "--split-mode", "layer", "--tensor-split", args.tensor_split,
           "--gpu-layers", "all", "--fit", "off", "--fit-target", args.fit_target,
           "--load-mode", "mmap", "--lazy-mode", "on", "--cache-ram", "0",
           "--cache-ssd-dir", str(cache_dir), "--cache-ssd-size", str(args.ssd_mib),
           "--cache-ssd-io", "streaming", "--ctx-size", str(case.context), "--parallel", "1",
           "--ctx-checkpoints", "24", "--checkpoint-min-step", "2048",
           "--cache-type-k", "q8_0", "--cache-type-v", "q8_0", "--flash-attn", "on",
           "--jinja", "--chat-template-file", str(TEMPLATE), "--reasoning-preserve",
           "--reasoning-budget", "24000", "--no-mmproj-offload",
           "--override-tensor", "^token_embd[.]weight$=CPU",
           "--override-tensor", "^output[.](weight|scale|input_scale)$=" + args.devices.split(",")[0],
           "--batch-size", str(args.batch), "--ubatch-size", str(case.ubatch or args.ubatch),
           "--threads", str(args.threads), "--threads-batch", str(args.threads),
           "--no-context-shift", "--metrics", "--no-webui", "--host", "127.0.0.1",
           "--port", str(args.port), "-lv", "4"]
    if args.offline:
        cmd += ["--offline"]
    if case.placement == "cache":
        # Explicit MoE placement is required: --moe-cache-fit preserves our tensor overrides.
        cmd += ["--n-cpu-moe", str(args.cpu_moe_layers)]
        if args.cache_mib:
            cmd += ["--moe-cache-mib", args.cache_mib]
        else:
            cmd += ["--moe-cache-fit"]
    if case.draft:
        # With -hf, draft-mtp makes llama.cpp resolve the MTP sidecar from
        # the same repo. No second HF repo or duplicate model download.
        cmd += ["--spec-type", "draft-mtp"]
        if args.models_dir:
            cmd += ["--model-draft", str(args.models_dir / f"mtp-{PREFIX}-MXFP4.gguf")]
        cmd += ["--spec-draft-device", args.draft_device, "--spec-draft-ngl", "all",
                "--spec-draft-override-tensor", "^token_embd[.]weight$=CPU",
                "--spec-draft-n-max", str(case.draft),
                "--spec-draft-sampling", "greedy", "--spec-draft-type-k", "q8_0",
                "--spec-draft-type-v", "q8_0", "--spec-draft-n-ubatch", str(args.draft_ubatch)]
    else:
        cmd += ["--spec-type", "none"]
    if case.workload == "vision":
        if args.models_dir:
            cmd += ["--mmproj", str(args.models_dir / f"mmproj-{PREFIX}-Q8_0.gguf")]
        else:
            # Native HF matching selects the closest projector quant, Q8_0
            # over BF16 for the IQ3 models in the default repository.
            cmd += ["--mmproj-auto"]
    else:
        cmd += ["--no-mmproj"]
    return cmd


def tokenize(http, name, text, special=False):
    return http.request(name, "/tokenize", {"content": text, "add_special": False, "parse_special": special})["tokens"]


def text_workload(args, target):
    base = args.workload.read_text(encoding="utf-8") if args.workload else FIXTURE
    # Distinct headings give every repeated document different token positions.
    return "\n".join(f"Section {i:06}:\n{base}" for i in range(max(1, target)))


def raw_bench(http, args, case):
    target = min(args.prompt_tokens if case.workload != "long" else int(case.context * .9),
                 case.context - args.completion - 2048)
    block = tokenize(http, "tokenize-fixture", text_workload(args, 1 if args.workload else 40))
    if not block:
        raise ValueError("fixture produced no tokens")
    tokens = (block * ((target + len(block) - 1) // len(block)))[:target]
    request = dict(prompt=tokens, seed=42, temperature=0.0, samplers=["temperature"], n_predict=args.completion,
                   cache_prompt=True, return_tokens=True, stream=False, n_probs=0)
    cold = http.request("cold", "/completion", request)
    warm = http.request("warm", "/completion", request)
    # No claim of identical output at different batch layouts; report the common prefix precisely.
    ct, wt = cold.get("tokens", []), warm.get("tokens", [])
    if not ct or not wt:
        raise ValueError("raw completion did not return token IDs")
    return {"prompt_tokens": len(tokens), "cold": cold.get("timings", {}), "warm": warm.get("timings", {}),
            "cold_wall_s": cold["_wall_s"], "warm_wall_s": warm["_wall_s"],
            "cold_tokens": ct, "warm_tokens": wt, "cold_warm_lcp": lcp(ct, wt),
            "cold_warm_tokens_equal": ct == wt}, request


def compaction_body(content, completion=64, instruction="Reply ACK without calling any tool."):
    user = {"role": "user", "content": "Remember checkpoint key NEMO-4517. " + content + "\n" + instruction}
    body = {"model": "llama-cpp", "input": [{"role": "developer", "content": "Preserve checkpoint keys."}, user],
            "tools": TOOLS, "reasoning": {"effort": "medium"}, "stream": True,
            "max_output_tokens": completion, "extra_params": {"temperature": 0.0, "seed": 42, "cache_prompt": True,
                                                      "reasoning_budget_tokens": 32}}
    return body


def compaction_chat(body):
    user = body["input"][1]
    # /apply-template uses the same server chat parser as Responses. Compare the
    # actual rendered bytes AND the token IDs, rather than infer LCP from timings.
    chat = {"messages": [{"role":"system","content":body["input"][0]["content"]}, user],
            "tools": [{"type":"function","function":{k:v for k,v in t.items() if k != "type"}} for t in TOOLS],
            "reasoning_effort":"medium"}
    return chat


def compaction_prefix(http, body, normal_prompt=None, nt=None):
    chat = compaction_chat(body)
    if normal_prompt is None:
        normal_prompt = http.request("template-normal", "/apply-template", chat)["prompt"]
    if nt is None:
        nt = tokenize(http, "template-normal-tokens", normal_prompt, special=True)
    compact_prompt = http.request("template-compaction", "/apply-template",
                                  dict(chat, chat_template_kwargs={"is_compaction":True}))["prompt"]
    ct = tokenize(http, "template-compaction-tokens", compact_prompt, special=True)
    prefix = {"bytes_preserved":compact_prompt.startswith(normal_prompt),
              "normal_tokens":len(nt), "token_lcp":lcp(nt,ct)}
    write_json(http.folder/"template-prefix.json", prefix)
    if not prefix["bytes_preserved"] or prefix["token_lcp"] != len(nt):
        raise ValueError(f"compaction prefix changed: {prefix}")
    return prefix


def finish_compaction(http, args, body, seed, prefix):
    trigger = dict(body, input=body["input"] + [{"type": "compaction_trigger"}], max_output_tokens=args.compaction_tokens,
                   extra_params=dict(body["extra_params"], reasoning_budget_tokens=256))
    compact = http.request("compact", "/v1/responses", trigger, stream=True)
    items = [i for i in compact.get("output", []) if i.get("type") == "compaction"]
    calls = [i for i in compact.get("output", []) if i.get("type") in ("function_call", "custom_tool_call", "tool_search_call")]
    payload = items[0].get("encrypted_content", "") if len(items) == 1 else ""
    if not payload.startswith("llama.cpp.compaction.v1\n") or not payload.split("\n", 1)[1].strip() or calls:
        raise ValueError("compaction did not produce exactly one non-empty checkpoint without tool calls")
    if len([e for e in compact["_output_item_events"] if e["data"].get("item", {}).get("type") == "compaction"]) != 2:
        raise ValueError("compaction did not emit one added/done lifecycle")
    prior = seed.get("usage", {}).get("input_tokens", 0)
    cached = compact.get("usage", {}).get("input_tokens_details", {}).get("cached_tokens", 0)
    replay = dict(body, input=[body["input"][0], items[0], {"role":"user","content":"What is the checkpoint key?"}])
    resumed = http.request("compact-replay", "/v1/responses", replay, stream=True)
    return dict(template_prefix=prefix, seed_input_tokens=prior, cache_n=cached, reuse_ratio=cached / max(1, prior),
                reuse_pass=prior > 0 and cached >= prior - min(2048, max(1, int(prior * .05))),
                checkpoint_chars=len(payload), key_in_checkpoint="NEMO-4517" in payload,
                key_in_resumed="NEMO-4517" in json.dumps(resumed.get("output", [])),
                completed=compact.get("status") == "completed", timings=compact.get("timings", {}),
                wall_s=compact["_wall_s"])


def compaction(http, args, case, long=False):
    content = text_workload(args, 2)
    if long:
        target = min(450000, int(case.context*.90)) - 2048
        probe = tokenize(http, "compact-probe", content)
        content = text_workload(args, max(1, int(2 * target / max(1, len(probe)))))
        actual = tokenize(http, "compact-check-length", content)
        # Keep a generous output reserve, without silently pretending to hit 450k.
        if len(actual) > case.context - 8192:
            content = text_workload(args, max(1, int(2 * (case.context - 8192) / max(1, len(probe)))))
    body = compaction_body(content)
    prefix = compaction_prefix(http, body)
    seed = http.request("compact-seed", "/v1/responses", body, stream=True)
    return finish_compaction(http, args, body, seed, prefix)


def progressive_accept(http, args, case):
    # Keep one Responses session/slot and grow only the user text. The
    # developer message, tools, reasoning effort and request tail stay stable,
    # so the rendered prefix can be reused instead of filling 450k twice.
    average = len(tokenize(http, "accept-estimate", text_workload(args, 40))) / 40
    if average <= 0:
        raise ValueError("empty progressive fixture")
    progress = {"stages": [], "complete": False}
    progress_file = http.folder / "progressive.json"
    previous_sections, previous_tokens = 0, []
    for target in args.accept_depths:
        # Estimate section count, then confirm actual rendered token count.
        # Avoid slicing text at a lossy tokenizer boundary.
        count = max(previous_sections + 1, int((target - 512) / average))
        for attempt in range(5):
            body = compaction_body(text_workload(args, count), args.completion,
                "Without calling any tool, summarize the design notes in six concise points and repeat the checkpoint key.")
            name = f"depth-{target}-render-{attempt}"
            normal = http.request(name, "/apply-template", compaction_chat(body))["prompt"]
            nt = tokenize(http, name + "-tokens", normal, special=True)
            if target - 1024 <= len(nt) <= target:
                break
            delta = int((target - 128 - len(nt)) / average)
            if delta == 0:
                delta = -1 if len(nt) > target else 1
            count = max(previous_sections + 1, count + delta)
        else:
            raise ValueError(f"unable to render within 1024 tokens of depth {target}: got {len(nt)}")
        common = lcp(previous_tokens, nt)
        # Growing only the user text may alter the final instruction/tail
        # of the preceding prompt, but the large prefix must remain stable.
        if previous_tokens and common < len(previous_tokens) - 1024:
            raise ValueError(f"unexpected prefix change at depth {target}: {common}/{len(previous_tokens)}")
        if target == args.accept_depths[-1]:
            prefix = compaction_prefix(http, body, normal, nt)
        say(f"Context-Fill {target}: {len(nt)} rendered tokens, prefix {common}")
        seed = http.request(f"depth-{target}", "/v1/responses", body, stream=True)
        usage, timings = seed.get("usage", {}), seed.get("timings", {})
        input_n = usage.get("input_tokens", 0)
        cached = usage.get("input_tokens_details", {}).get("cached_tokens", 0)
        # The Responses path adds BOS on this model, and may restore a
        # recurrent checkpoint just before the template LCP.
        reuse_ok = not previous_tokens or cached >= common - min(8192, max(2048, int(common*.02)))
        row = dict(target=target, sections=count, rendered_tokens=len(nt), input_tokens=input_n,
                   expected_common_prefix=common, cached_tokens=cached,
                   new_tokens=timings.get("prompt_n", input_n-cached),
                   reuse_pass=reuse_ok, status=seed.get("status"), timings=timings,
                   wall_s=seed["_wall_s"], key_in_response="NEMO-4517" in json.dumps(seed.get("output", [])))
        progress["stages"].append(row)
        write_json(progress_file, progress)
        say(f"Depth {input_n}: cached {cached}, new {row['new_tokens']}, "
            f"PP {timings.get('prompt_per_second', 0):.2f} t/s, TG {timings.get('predicted_per_second', 0):.2f} t/s")
        if seed.get("status") not in ("completed", "incomplete") or abs(input_n - len(nt)) > 8:
            raise ValueError(f"Responses prompt differs from measured rendering: {input_n}/{len(nt)}")
        if not reuse_ok:
            raise ValueError(f"progressive prefix reuse too low at depth {target}; do not fill the next depth")
        if target == args.accept_depths[-1]:
            say(f"Compaction at {input_n} tokens (reuse final stage, no second context fill)")
            progress["compaction"] = finish_compaction(http, args, body, seed, prefix)
            c = progress["compaction"]
            progress["complete"] = all(c[k] for k in ("reuse_pass", "key_in_checkpoint", "key_in_resumed", "completed"))
            write_json(progress_file, progress)
        previous_sections, previous_tokens = count, nt
    return progress


def vision(http):
    import base64
    def chunk(name, data):
        return struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data) & 0xffffffff)
    # Deterministic two-color test image, not a private user screenshot.
    row = b"\0" + b"\xff\0\0" * 64 + b"\0\0\xff" * 64
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 128, 64, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(row * 64)) + chunk(b"IEND", b"")
    (http.folder / "vision-fixture.png").write_bytes(png)
    image = {"type": "input_image", "image_url": "data:image/png;base64," + base64.b64encode(png).decode()}
    base = {"model":"llama-cpp","reasoning":{"effort":"low"},"max_output_tokens":256,"stream":True,
            "extra_params":{"temperature":0.0,"seed":42,"reasoning_budget_tokens":64}}
    user = {"role":"user","content":[{"type":"input_text","text":"Which colors are on the left and right?"}, image]}
    first = http.request("vision-user", "/v1/responses", dict(base, input=[user]), stream=True)
    second = http.request("vision-tool", "/v1/responses", dict(base, tools=TOOLS, input=[
        {"role":"user","content":"Describe the image returned by the tool. Which colors are on the left and right?"},
        {"type":"function_call","name":"read_note","call_id":"image1","arguments":'{"name":"image"}'},
        {"type":"function_call_output","call_id":"image1","output":[image]}]), stream=True)
    def colors(result):
        text = json.dumps(result.get("output", [])).lower()
        return "red" in text and "blue" in text
    return {"user_colors_present":colors(first), "tool_colors_present":colors(second)}



def prepare_accept_restore(args, binary, case, cmd, cache_dir):
    """Reuse the actual acceptance snapshot, without modifying its files."""
    source = args.restore_accept
    report = json.loads((source / "report.json").read_text())
    entries = [e for e in report["cases"] if e.get("status") == "ok" and
               e.get("result", {}).get("progressive", {}).get("complete")]
    if not report.get("complete") or len(entries) != 1:
        raise ValueError("restore requires one completed progressive acceptance case")
    old = entries[0]
    old_case = Case(**old["case"])
    if dataclasses.replace(old_case, workload="ssd") != case:
        raise ValueError("restore case must match acceptance quant, context, MTP and placement")
    if report["binary"]["sha256"] != sha(binary) or report["template_sha256"] != sha(TEMPLATE):
        raise ValueError("restore requires the same server binary and template")
    if report["args"]["compaction_tokens"] != args.compaction_tokens:
        raise ValueError("restore requires the same compaction token limit")
    old_folder = source / old_case.label
    old_argv = json.loads((old_folder / "launch.json").read_text())["argv"]
    original = Path(old_argv[old_argv.index("--cache-ssd-dir") + 1])
    expected = list(old_argv)
    expected[0] = str(binary)
    expected[expected.index("--cache-ssd-dir") + 1] = str(cache_dir)
    expected[expected.index("--port") + 1] = str(args.port)
    if cmd != expected:
        raise ValueError("restore launch options differ from acceptance; use the identical settings")
    snapshots = sorted(original.rglob("*.lsc"))
    if not snapshots or original.resolve() == cache_dir.resolve():
        raise ValueError(f"acceptance SSD snapshots unavailable: {original}")
    copied = []
    for src in snapshots:
        rel = src.relative_to(original)
        dst = cache_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["cp", "--reflink=auto", "--preserve=timestamps", "--", str(src), str(dst)], check=True)
        copied.append({"file": str(rel), "bytes": dst.stat().st_size})
    stage = old["result"]["progressive"]["stages"][-1]
    name = f"depth-{stage['target']}"
    body = json.loads((old_folder / f"{name}-request.json").read_text())
    seed = json.loads((old_folder / f"{name}-response.json").read_text())
    prefix = json.loads((old_folder / "template-prefix.json").read_text())
    return body, seed, prefix, copied


def ssd_metrics(http, name):
    with urllib.request.urlopen(http.base + "/metrics", timeout=10) as response:
        raw = response.read().decode()
    (http.folder / f"{name}.prom").write_text(raw)
    metrics = {}
    for line in raw.splitlines():
        if line.startswith("llamacpp:prompt_cache_ssd_"):
            key, value = line.split()
            metrics[key.removeprefix("llamacpp:")] = float(value)
    return metrics


def restore_acceptance(http, args, restore):
    body, seed, prefix, copied = restore
    before = ssd_metrics(http, "ssd-before")
    if before.get("prompt_cache_ssd_entries", 0) <= 0:
        raise ValueError("SSD snapshots were not indexed; skip expensive context fill")
    say(f"Restore acceptance: {seed['usage']['input_tokens']} tokens from SSD, no seed request")
    result = finish_compaction(http, args, body, seed, prefix)
    after = ssd_metrics(http, "ssd-after")
    hit = after.get("prompt_cache_ssd_hits_total", 0) > before.get("prompt_cache_ssd_hits_total", 0)
    complete = hit and all(result[k] for k in ("reuse_pass", "key_in_checkpoint", "key_in_resumed", "completed"))
    result = {"source": str(args.restore_accept), "snapshots": copied,
              "metrics_before": before, "metrics_after": after, "ssd_hit": hit,
              "compaction": result, "complete": complete}
    write_json(http.folder / "ssd-accept-restore.json", result)
    say(f"SSD hit={hit}, reuse={result['compaction']['reuse_ratio']:.4%}, "
        f"compaction={result['compaction']['wall_s']:.2f} s, pass={complete}")
    return result


def run_case(args, env, binary, case, folder, cache_dir):
    folder.mkdir(parents=True)
    cache_dir.mkdir(parents=True)
    cmd = command_for(args, case, binary, cache_dir)
    local_env = dict(env)
    for key, value in kernel_env(case).items():
        if value is None:
            local_env.pop(key, None)  # exercise the actual compiled default
        else:
            local_env[key] = value
    # Routing trace changes the cache implementation (disables in-graph
    # lookup). Profiling the production path must not implicitly enable it.
    local_env.pop("LLAMA_MOE_CACHE_TRACE", None)
    if args.trace:
        local_env["LLAMA_MOE_CACHE_TRACE"] = str(folder / "expert-routing.trace")
    if case.workload == "profile":
        profiler = shutil.which("rocprofv3", path=env.get("PATH"))
        if not profiler:
            raise RuntimeError("rocprofv3 not found in ROCm SDK")
        # Prefer only the relevant traces instead of every runtime API
        # category. Persist help for version/option diagnostics. The memory
        # allocation trace is optional on SDK variants where it is absent.
        help_result = subprocess.run([profiler, "--help"], env=local_env,
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     text=True, errors="replace", timeout=30, check=False)
        (folder / "rocprofv3-help.txt").write_text(help_result.stdout, encoding="utf-8")
        trace_args = ["--kernel-trace", "--memory-copy-trace", "--hip-runtime-trace"]
        if "--memory-allocation-trace" in help_result.stdout:
            trace_args.append("--memory-allocation-trace")
        cmd = [profiler, *trace_args, "--output-format", "csv",
               "--output-directory", str(folder / "gpu-raw"), "--", *cmd]
    result = {}
    native_candidate = case.opt_variant == "native-gdp-candidate"
    restore = prepare_accept_restore(args, binary, case, cmd, cache_dir) if args.restore_accept else None
    with server(cmd, local_env, folder, args) as http:
        http.request("props", "/props")
        if case.workload == "native-gdp":
            layout_enabled = "NemoChonk native GDP state layout 128x64" in (folder / "server.log").read_text(errors="replace")
            if layout_enabled != native_candidate:
                raise RuntimeError(f"Native GDP layout mismatch for {case.opt_variant}; stopping before context fill")
        ready_to_bench = True
        if case.workload == "tune":
            gpu_mem = memory_sample()["gpus"]
            ready = {pci: (gpu_mem[pci]["total"] - gpu_mem[pci]["used"]) / (1024**2)
                     for pci in args.tune_reserve}
            ready_to_bench = all(ready[pci] >= reserve for pci, reserve in args.tune_reserve.items())
            result["tune_readiness"] = {"free_mib":ready, "min_free_mib":args.tune_reserve,
                                        "accepted":ready_to_bench}
        if not ready_to_bench:
            say("VRAM reserve below target after startup; skip context fill")
        elif restore is not None:
            result["ssd_restore_accept"] = restore_acceptance(http, args, restore)
        elif case.workload == "vision":
            result["vision"] = vision(http)
        elif case.workload == "compat":
            result["compaction"] = compaction(http, args, case)
        elif case.workload == "accept":
            result["progressive"] = progressive_accept(http, args, case)
        else:
            result["bench"], request = raw_bench(http, args, case)
            if case.workload == "long" and case.context == max(args.contexts):
                result["compaction"] = compaction(http, args, case, long=True)
            elif case.workload == "bench" and args.compaction_smoke:
                result["compaction"] = compaction(http, args, case)
            if case.workload == "ssd" or native_candidate:
                # Keep the performance data even if a later SSD smoke fails.
                if native_candidate:
                    write_json(folder / "native-gdp-bench.json", result)
                # Displace the active slot to persist its long prompt before restarting.
                http.request("ssd-displace", "/completion", dict(request, prompt="An unrelated request.", n_predict=4))
    if case.sparse_min_kv != 0 or case.indexer_backend_tile != 0:
        log_text = (folder / "server.log").read_text(errors="replace")
        result["kernel_graph_markers"] = [line for line in log_text.splitlines()
            if "NemoChonk direct sparse attention layer" in line or "NemoChonk backend-local indexer layer" in line]
        if case.sparse_min_kv != 0 and case.context >= (case.sparse_min_kv or 16384) and not any(
                "direct sparse attention layer" in line for line in result["kernel_graph_markers"]):
            result["kernel_dispatch_warning"] = "Sparse candidate was requested but no sparse graph selection marker was logged"

    if case.workload in ("optimize", "gdp", "native-gdp"):
        markers = [line for line in (folder / "server.log").read_text(errors="replace").splitlines()
                   if "Nemo HIP fusion:" in line or "Nemo HIP lowbit MMB:" in line or "Nemo HIP GDP:" in line or "Nemo HIP native GDP:" in line]
        result["optimization_markers"] = markers
        if case.workload == "gdp":
            gdp_markers = [line for line in markers if "Nemo HIP GDP:" in line]
            result["gdp_markers"] = gdp_markers
            if bool(gdp_markers) != (case.opt_variant == "gdp-candidate"):
                raise RuntimeError(f"GDP dispatch mismatch for {case.opt_variant}; inspect server.log")
        if case.workload == "native-gdp":
            native_markers = [line for line in markers if "Nemo HIP native GDP:" in line]
            result["native_gdp_markers"] = native_markers
            result["native_gdp_fusions"] = {kind: any(kind in line for line in native_markers)
                                             for kind in ("replay + fused pending", "replay + fused state")}
            if bool(native_markers) != native_candidate:
                raise RuntimeError(f"Native GDP dispatch mismatch for {case.opt_variant}; see server.log")
        bench = result["bench"]
        say(f"PP {bench['cold'].get('prompt_per_second', 0):.2f} t/s, "
            f"TG cold {bench['cold'].get('predicted_per_second', 0):.2f} t/s, "
            f"warm {bench['warm'].get('predicted_per_second', 0):.2f} t/s, "
            f"dispatch markers: {len(markers)}")
    if (case.workload == "ssd" and restore is None) or native_candidate:
        cache_files = list(cache_dir.rglob("*.lsc"))
        if native_candidate and not cache_files:
            raise RuntimeError("native GDP SSD smoke: no persisted snapshot, skip restart")
        with server(cmd, local_env, folder, args, "-restart") as http:
            before = ssd_metrics(http, "native-ssd-before") if native_candidate else {}
            if native_candidate and before.get("prompt_cache_ssd_entries", 0) <= 0:
                raise RuntimeError("native GDP SSD smoke: no indexed snapshot, skip restore fill")
            restored = http.request("ssd-restore", "/completion", request)
            restored_tokens = restored.get("tokens", [])
            timing = restored.get("timings", {})
            cached = timing.get("cache_n", 0)
            result["ssd"] = {"restored_timing":timing, "reused_prompt":cached > 0,
                             "same_tokens":restored_tokens == result["bench"]["cold_tokens"],
                             "same_warm_tokens":restored_tokens == result["bench"]["warm_tokens"],
                             "token_lcp":lcp(restored_tokens, result["bench"]["warm_tokens"]),
                             "cache_files":len(cache_files)}
            if native_candidate:
                # Restore the same 32k request after a server restart. Reuse
                # must come from the SSD, not merely from the previous slot.
                after = ssd_metrics(http, "native-ssd-after")
                hit = after.get("prompt_cache_ssd_hits_total", 0) > before.get("prompt_cache_ssd_hits_total", 0)
                result["ssd"].update(metrics_before=before, metrics_after=after, hit=hit,
                                     reuse_pass=hit and cached >= result["bench"]["prompt_tokens"] - 2048)
                write_json(folder / "native-gdp-bench.json", result)
                say(f"Native GDP SSD restore: {cached} cached tokens; SSD hit={hit}; "
                    f"same warm tokens={result['ssd']['same_warm_tokens']}")
                # Lightweight Responses/compaction smoke; no 450k fill.
                result["compaction"] = compaction(http, args, case)
                say(f"Native GDP compaction: reuse={result['compaction']['reuse_ratio']:.3f}, "
                    f"completed={result['compaction']['completed']}")

    peaks, gtt_peaks, min_free = {}, {}, {}
    memory_paths = [folder / "memory.jsonl"] if case.workload == "native-gdp" else folder.glob("memory*.jsonl")
    for path in memory_paths:
        for line in path.read_text().splitlines():
            for dev, mem in json.loads(line)["gpus"].items():
                peaks[dev] = max(peaks.get(dev, 0), mem["used"])
                free = mem["total"] - mem["used"]
                min_free[dev] = min(min_free.get(dev, free), free)
                if "gtt_used" in mem:
                    gtt_peaks[dev] = max(gtt_peaks.get(dev, 0), mem["gtt_used"])
    result["peak_driver_vram_bytes"] = peaks
    result["min_driver_free_vram_bytes"] = min_free
    result["peak_driver_gtt_bytes"] = gtt_peaks
    if case.workload == "tune":
        initial = json.loads((folder / "memory-start.json").read_text())["gpus"]
        free = {pci: min_free.get(pci, 0) / (1024**2) for pci in args.tune_reserve}
        gtt_growth = {pci: (gtt_peaks.get(pci, 0) - initial[pci].get("gtt_used", 0)) / (1024**2)
                      for pci in args.tune_reserve}
        reserve_ok = all(free[pci] >= reserve for pci, reserve in args.tune_reserve.items())
        all_counters = all("gtt_used" in initial[pci] and pci in gtt_peaks for pci in args.tune_reserve)
        result["tune_qualification"] = {"qualified": bool("bench" in result and reserve_ok and all_counters and
                                                            all(v <= 1024 for v in gtt_growth.values()) and
                                                            not result.get("kernel_dispatch_warning") and
                                                            not (folder / "tune-guard.json").exists()),
                                        "min_free_mib":free, "peak_gtt_growth_mib":gtt_growth,
                                        "gtt_counters_available":all_counters,
                                        "samples":sum(1 for _ in (folder / "memory.jsonl").open())}
    if case.workload == "profile":
        subprocess.run([sys.executable, str(ROOT/"scripts/moe-measure/profile.py"), str(folder/"gpu-raw"),
                        "--output", str(folder/"gpu-summary.json")], check=True)
        summary = json.loads((folder/"gpu-summary.json").read_text())
        if not summary["kernels"]:
            raise RuntimeError("rocprofv3 produced no kernel trace; see launch.json/server.log")
        result["profile"] = {
            "kernel_groups": len(summary["kernels"]),
            "kernel_calls": sum(k["calls"] for k in summary["kernels"]),
            "tables": summary["tables"],
            "coverage_warnings": summary["coverage_warnings"],
            "routing_trace_enabled": args.trace,
        }
        say(f"Profiler: {result['profile']['kernel_calls']} kernel dispatches, "
            f"{result['profile']['kernel_groups']} agent/kernel groups")
    return result


def compare_optimizations(results):
    variants = {e["case"]["opt_variant"]: e["result"] for e in results
                if e["status"] == "ok" and e["case"].get("opt_variant")}
    pairs = []
    for a, b in (("baseline", "fusion"), ("fusion", "lowbit"), ("baseline", "lowbit"),
                 ("gdp-baseline", "gdp-candidate"), ("native-gdp-baseline", "native-gdp-candidate")):
        if a not in variants or b not in variants:
            continue
        x, y = variants[a], variants[b]
        bx, by = x["bench"], y["bench"]
        comparison = {"baseline": a, "candidate": b,
                      "dispatch_markers": y["optimization_markers"]}
        for run in ("cold", "warm"):
            comparison[run] = {
                "token_lcp": lcp(bx[run + "_tokens"], by[run + "_tokens"]),
                "same_greedy_tokens": bx[run + "_tokens"] == by[run + "_tokens"],
                "token_counts": [len(bx[run + "_tokens"]), len(by[run + "_tokens"])],
                "timings": [bx[run], by[run]],
                "wall_s": [bx[run + "_wall_s"], by[run + "_wall_s"]],
                "draft_counts": [bx[run].get("draft_n"), by[run].get("draft_n")],
                "draft_accepted": [bx[run].get("draft_n_accepted"), by[run].get("draft_n_accepted")],
            }
        comparison["peak_driver_vram_bytes"] = [x["peak_driver_vram_bytes"], y["peak_driver_vram_bytes"]]
        comparison["peak_driver_gtt_bytes"] = [x["peak_driver_gtt_bytes"], y["peak_driver_gtt_bytes"]]
        pairs.append(comparison)
    return pairs


def compare_cases(results):
    comparisons = []
    for left in results:
        if left.get("status") != "ok" or left["case"]["draft"] != 0 or "bench" not in left["result"]:
            continue
        a = left["case"]
        for right in results:
            if right.get("status") != "ok" or right["case"]["draft"] == 0 or "bench" not in right["result"]:
                continue
            b = right["case"]
            if any(a[k] != b[k] for k in ("quant","context","placement","workload","indexer_tile","indexer_backend_tile","sparse_min_kv","ubatch")):
                continue
            x, y = left["result"]["bench"], right["result"]["bench"]
            comparisons.append({"quant":a["quant"],"context":a["context"], "draft":b["draft"],
                                "same_greedy_tokens":x["cold_tokens"] == y["cold_tokens"],
                                "token_lcp":lcp(x["cold_tokens"],y["cold_tokens"]),
                                "ar_decode_tps":x["cold"].get("predicted_per_second"),
                                "mtp_decode_tps":y["cold"].get("predicted_per_second"),
                                "draft_n":y["cold"].get("draft_n"),"draft_accepted":y["cold"].get("draft_n_accepted")})
    return comparisons


def compare_indexers(results):
    comparisons = []
    for left in results:
        if left.get("status") != "ok" or any(left["case"].get(k) != 0 for k in ("indexer_tile", "indexer_backend_tile", "sparse_min_kv")) or "bench" not in left["result"]:
            continue
        a = left["case"]
        for right in results:
            if right.get("status") != "ok" or all(right["case"].get(k) == 0 for k in ("indexer_tile", "indexer_backend_tile", "sparse_min_kv")) or "bench" not in right["result"]:
                continue
            b = right["case"]
            if any(a[k] != b[k] for k in ("quant", "context", "draft", "placement", "workload", "ubatch")):
                continue
            x, y = left["result"], right["result"]
            xb, yb = x["bench"], y["bench"]
            comparisons.append({
                "baseline": a, "candidate": b,
                "same_greedy_tokens": xb["cold_tokens"] == yb["cold_tokens"],
                "token_lcp": lcp(xb["cold_tokens"], yb["cold_tokens"]),
                "baseline_cold": xb["cold"], "candidate_cold": yb["cold"],
                "baseline_warm": xb["warm"], "candidate_warm": yb["warm"],
                "baseline_peak_vram": x["peak_driver_vram_bytes"],
                "candidate_peak_vram": y["peak_driver_vram_bytes"],
                "baseline_peak_gtt": x["peak_driver_gtt_bytes"],
                "candidate_peak_gtt": y["peak_driver_gtt_bytes"],
            })
    return comparisons


def archive(folder):
    # No GGUFs, caches or core dumps in the handoff. Caches live outside the report.
    path = folder.with_name(folder.name + "-handoff.tar.gz")
    with tarfile.open(path, "w:gz") as tar:
        for file in sorted(folder.rglob("*")):
            if file.is_file() and not file.is_symlink() and file.name != "core" and not file.name.startswith("core."):
                tar.add(file, arcname=str(Path(folder.name) / file.relative_to(folder)))
    return path


def int_list(text):
    return [int(x) for x in text.split(",")]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase", choices=("quick","matrix","compat","long","ssd","vision","profile","tune","accept","optimize","gdp","native-gdp","all"), default="quick")
    p.add_argument("--quant", action="append", choices=QUANTS)
    p.add_argument("--case", help="Run only labels containing this substring (use --dry-run to list)")
    p.add_argument("--placement", choices=("auto","resident","cache"), default="auto")
    source = p.add_mutually_exclusive_group()
    source.add_argument("--hf-repo", default=REPO, help="HF repository (default: %(default)s); :quant is added by the harness")
    source.add_argument("--models-dir", type=Path, help="Use explicit local GGUFs instead of native HF resolution")
    p.add_argument("--offline", action="store_true", help="Use llama.cpp's existing HF cache without network access")
    p.add_argument("--rocm", type=Path, default=SDK)
    p.add_argument("--build-dir", type=Path, default=ROOT / "build-rocm-nemochonk")
    p.add_argument("--binary", type=Path, help="Reuse an already built llama-server; skips build")
    p.add_argument("--skip-tests", action="store_true", help="Skip C++ regression binaries (recorded in report)")
    p.add_argument("--jobs", type=int, default=28, help="Parallel build jobs (default: %(default)s; adjust for available CPU/RAM)")
    p.add_argument("--devices", default="ROCm0,ROCm1")
    p.add_argument("--draft-device", default="ROCm0")
    p.add_argument("--tensor-split", default="58,42", help="Layer ratio; provisional, adjust with measured VRAM")
    p.add_argument("--fit-target",default="768,512",help="Per-device free MiB for cache fitter")
    p.add_argument("--cpu-moe-layers", type=int, default=40, help="Main layers with host experts in cache cases")
    p.add_argument("--cache-mib", help="Explicit per-device expert cache budget instead of --moe-cache-fit")
    p.add_argument("--short-context",type=int,default=32768)
    p.add_argument("--contexts",type=int_list,default=[128000,256000,400000,500000])
    p.add_argument("--accept-depths", type=int_list, default=[32768,128000,256000,450000],
                   help="Progressive actual Responses input depths for accept; one final compaction")
    p.add_argument("--draft-lengths",type=int_list,default=[0,1,2,3])
    p.add_argument("--long-draft",type=int,default=3)
    p.add_argument("--batch",type=int,default=1024)
    p.add_argument("--indexer-tiles", type=int_list,
                   help="NemoChonk query row tiles: 0=upstream, 16/32/64/128=experimental; comma-separated A/B runs")
    p.add_argument("--indexer-backend-tiles", type=int_list,
                   help="Backend-local exact query tiles: 0=upstream, 16/32/64/128=experimental; mutually exclusive with --indexer-tiles")
    p.add_argument("--sparse-min-kv", type=int,
                   help="Override automatic sparse threshold (0=off; default: compiled dispatcher)")
    p.add_argument("--kernel-ab", action="store_true",
                   help="Exactly baseline (dense) vs candidate (backend tile 32 + sparse from 16384 KV cells)")
    p.add_argument("--ubatch",type=int,default=256)
    p.add_argument("--tune-ubatches", type=int_list, default=[128,256,512,1024],
                   help="Main microbatch sizes for short tune cases; draft ubatch stays fixed")
    p.add_argument("--tune-reserve", action="append", default=[], metavar="PCI=MiB",
                   help="Required free VRAM per GPU for tune qualification (repeat per GPU)")

    p.add_argument("--draft-ubatch",type=int,default=256)
    p.add_argument("--threads",type=int,default=16)
    p.add_argument("--prompt-tokens",type=int,default=8192)
    p.add_argument("--completion",type=int,default=128)
    p.add_argument("--compaction-tokens",type=int,default=2048)
    p.add_argument("--compaction-smoke",action="store_true", help="Run real Responses compaction on each short case")
    p.add_argument("--ssd-mib",type=int,default=20000)
    p.add_argument("--restore-accept", type=Path, help="For phase ssd: reuse a completed local acceptance report and its SSD snapshots instead of refilling")
    p.add_argument("--workload",type=Path,help="Optional sanitized text fixture; included in request logs")
    p.add_argument("--trace",action="store_true",help="Record selected-expert trace (may be very large)")
    p.add_argument("--measure",action="store_true",help="Build with LLAMA_MOE_MEASURE (separate build dir recommended)")
    p.add_argument("--port",type=int,default=18080)
    p.add_argument("--startup-timeout",type=int,default=7200,help="Seconds for initial HF download and model load (default: %(default)s)")
    p.add_argument("--timeout",type=int,default=7200)
    p.add_argument("--output",type=Path,default=ROOT/"bench-results")
    p.add_argument("--cache-root",type=Path,default=Path.home()/".cache/llama-nemochonk-bench")
    p.add_argument("--dry-run",action="store_true",help="Print exact planned cases/argv without building or running")
    args = p.parse_args()
    if args.models_dir:
        args.models_dir=args.models_dir.expanduser().resolve()
    elif ":" in args.hf_repo or len(args.hf_repo.split("/")) != 2 or not all(args.hf_repo.split("/")):
        p.error("--hf-repo must be owner/repository without a :quant suffix; use --quant")
    if args.measure and args.build_dir == ROOT/"build-rocm-nemochonk":
        args.build_dir=ROOT/"build-rocm-nemochonk-measure"
    if args.workload:
        args.workload=args.workload.expanduser().resolve()
    if args.restore_accept:
        args.restore_accept = args.restore_accept.expanduser().resolve()
        if args.phase != "ssd" or not args.binary or not args.skip_tests or args.trace or args.measure:
            p.error("--restore-accept requires phase ssd, the original --binary, --skip-tests and no tracing/profiling")
    for name in ("jobs","batch","ubatch","draft_ubatch","threads","prompt_tokens","completion","short_context","ssd_mib","timeout","startup_timeout","compaction_tokens"):
        if getattr(args,name) <= 0:
            p.error(f"--{name.replace('_','-')} must be positive")
    if args.ubatch > args.batch or args.draft_ubatch > args.batch or min(args.contexts+[args.short_context]) <= args.completion + 4096:
        p.error("invalid batch or context size")
    if any(d not in (0,1,2,3) for d in args.draft_lengths+[args.long_draft]) or not 1 <= args.cpu_moe_layers <= 40:
        p.error("draft lengths 0..3, CPU MoE layers 1..40")
    if args.indexer_tiles is not None and any(tile not in (0, 16, 32, 64, 128) for tile in args.indexer_tiles):
        p.error("--indexer-tiles accepts only 0,16,32,64,128")
    if args.indexer_backend_tiles is not None:
        if args.indexer_tiles is not None:
            p.error("choose either --indexer-tiles or --indexer-backend-tiles")
        if any(tile not in (0, 16, 32, 64, 128) for tile in args.indexer_backend_tiles):
            p.error("--indexer-backend-tiles accepts only 0,16,32,64,128")
    if args.sparse_min_kv not in (None, 0) and not 4096 <= args.sparse_min_kv <= 2147483647:
        p.error("--sparse-min-kv must be 0 or at least 4096")
    if args.kernel_ab and (args.indexer_tiles is not None or args.indexer_backend_tiles is not None or args.sparse_min_kv is not None):
        p.error("--kernel-ab selects the two paired configurations; do not combine with individual indexer/sparse switches")
    if args.phase == "tune":
        if args.placement == "resident" or not args.cache_mib:
            p.error("tune requires fixed cache placement and --cache-mib")
        if args.kernel_ab or args.indexer_tiles is not None or args.indexer_backend_tiles is not None or args.sparse_min_kv is not None:
            p.error("tune uses the compiled automatic kernel policy")
        if any(ub <= 0 or ub > args.batch or ub > 1024 for ub in args.tune_ubatches):
            p.error("tune ubatches must be 1..min(batch,1024)")
        try:
            reserves = {k:int(v) for k,v in (item.split("=") for item in args.tune_reserve)}
            if len(reserves) != len(args.devices.split(",")) or any(v < 128 for v in reserves.values()):
                raise ValueError()
        except ValueError:
            p.error("tune needs one unique --tune-reserve PCI=MiB per inference GPU (>=128 MiB)")
        args.tune_reserve = reserves
    if args.phase in ("optimize", "gdp", "native-gdp"):
        if args.kernel_ab or args.indexer_tiles is not None or args.indexer_backend_tiles is not None or args.sparse_min_kv is not None:
            p.error(f"{args.phase} uses the compiled automatic indexer/sparse policy")
        if args.placement == "resident" or not args.cache_mib:
            p.error(f"{args.phase} requires cache placement and a fixed --cache-mib")
        if args.trace or args.measure:
            p.error(f"{args.phase} measures the normal production path, without routing traces or instrumentation")
    if args.phase == "native-gdp" and not 1 <= args.long_draft <= 3:
        p.error("native-gdp requires MTP replay with 1..3 draft tokens")
    if args.phase == "accept":
        if (not args.accept_depths or args.accept_depths != sorted(set(args.accept_depths)) or
                min(args.accept_depths) < 4096 or
                max(args.accept_depths) + args.compaction_tokens + 4096 > args.short_context):
            p.error("accept depths must be strictly increasing, >=4096, and leave room for compaction")
        if args.kernel_ab or args.indexer_tiles is not None or args.indexer_backend_tiles is not None or args.sparse_min_kv is not None:
            p.error("accept uses the compiled automatic kernel policy")
    cases=make_plan(args)
    if not cases:
        p.error("no matching cases")
    binary=(args.binary or args.build_dir/"bin/llama-server").expanduser().resolve()
    stamp=dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    if args.dry_run:
        for case in cases:
            print(json.dumps({"case":dataclasses.asdict(case),"argv":command_for(args,case,binary,args.cache_root/stamp/case.label),
                              "env":kernel_env(case)},ensure_ascii=False))
        return 0
    if port_open(args.port):
        p.error(f"port {args.port} already occupied")
    required = set()
    if args.models_dir:
        required = {model_path(args,c) for c in cases}
        if any(c.draft for c in cases):
            required.add(args.models_dir/f"mtp-{PREFIX}-MXFP4.gguf")
        if any(c.workload=="vision" for c in cases):
            required.add(args.models_dir/f"mmproj-{PREFIX}-Q8_0.gguf")
        missing=[str(x) for x in sorted(required) if not x.is_file()]
        if missing:
            p.error("missing GGUF files:\n"+"\n".join(missing)+"\nDownload from "+REPO)
    folder=(args.output/f"nemochonk-{stamp}-{os.getpid()}").resolve()
    folder.mkdir(parents=True)
    cache=(args.cache_root/folder.name).expanduser().resolve()
    if cache == folder or folder in cache.parents:
        p.error("cache root must be outside the handoff directory")
    report={"revision":git("rev-parse","HEAD"),"dirty":git("status","--short"),"args":vars(args),
            "cases":[],"tests":{},"complete":False}
    report["args"]={k:str(v) if isinstance(v,Path) else v for k,v in report["args"].items()}
    if args.models_dir:
        report["models"]=[{"path":str(f),"size":f.stat().st_size,"mtime_ns":f.stat().st_mtime_ns} for f in sorted(required)]
    else:
        # The server logs record the exact resolved cache paths and tensor
        # metadata; these are requested references, not verified local files.
        report["models"]=[{"hf_repo":f"{args.hf_repo}:{q}"} for q in sorted({c.quant for c in cases})]
        if any(c.draft for c in cases):
            report["models"].append({"hf_repo":args.hf_repo,"sidecar":"mtp","resolution":"automatic"})
        if any(c.workload=="vision" for c in cases):
            report["models"].append({"hf_repo":args.hf_repo,"sidecar":"mmproj","resolution":"automatic"})
    def save():
        write_json(folder/"report.json",report)
    try:
        env=rocm_env(args.rocm)
        env.update(GGML_ROCM_MALLOC_STAGE_POOL="1",GGML_ROCM_MALLOC_STAGE_POOL_MIB="512")
        env.pop("GGML_ROCM_MALLOC_STAGE_POOL_TENSOR",None)
        if not args.binary:
            targets=("llama-server",)+(() if args.skip_tests else TESTS)
            if args.phase in ("optimize", "gdp") and not args.skip_tests:
                targets += ("test-backend-ops",)
            if args.phase == "native-gdp" and not args.skip_tests:
                targets += ("test-nemochonk-gdp",)
            build_targets(ROOT,args.build_dir.resolve(),env,args.jobs,args.measure,targets,
                          extra=("-DLLAMA_BUILD_TOOLS=ON","-DLLAMA_BUILD_SERVER=ON","-DLLAMA_BUILD_TESTS=ON",
                                 "-DLLAMA_BUILD_UI=OFF","-DLLAMA_USE_PREBUILT_UI=OFF"),log=folder/"build.log")
        report["binary"]={"path":str(binary),"sha256":sha(binary)}
        report["template_sha256"]=sha(TEMPLATE)
        for command in (("lspci","-nnk"), ("lscpu",), ("uname","-a"), ("rocminfo",)):
            if shutil.which(command[0], path=env.get("PATH")):
                with (folder/f"{command[0]}.txt").open("wb") as log:
                    subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=60, check=False)
        if not args.skip_tests:
            for test in TESTS:
                say(f"Regression: {test}")
                with (folder/f"{test}.log").open("wb") as log:
                    subprocess.run([str(binary.parent/test)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,
                                   timeout=600,check=True)
                report["tests"][test]="passed"
                save()
            if args.phase == "optimize":
                ops = "NEMO_SOFTCAP_RELU_SQR,NEMO_HC_WRITE,NEMO_LOWBIT_MMB,NEMO_LOWBIT_MMB_ID"
                test_env = dict(env, GGML_HIP_NEMO_FUSIONS="1", GGML_HIP_MMB_LOWBIT="1")
                for device in dict.fromkeys(args.devices.split(",") + [args.draft_device]):
                    name = f"test-nemochonk-optimizations-{device}"
                    say(f"GPU regression: {name}")
                    path = folder / f"{name}.log"
                    with path.open("wb") as log:
                        subprocess.run([str(binary.parent/"test-backend-ops"), "test", "-b", device, "-o", ops],
                                       cwd=ROOT, env=test_env, stdout=log, stderr=subprocess.STDOUT,
                                       timeout=600, check=True)
                    log_text = path.read_text(errors="replace")
                    expected = ("Nemo HIP fusion: softcap-relu-sqr", "Nemo HIP fusion: hc-write",
                                "Nemo HIP lowbit MMB: iq3_xxs dense", "Nemo HIP lowbit MMB: iq3_xxs routed",
                                "Nemo HIP lowbit MMB: iq2_s dense", "Nemo HIP lowbit MMB: iq2_s routed")
                    missing = [marker for marker in expected if marker not in log_text]
                    report["tests"][name] = {"passed":True, "missing_dispatch_markers":missing}
                    save()
                    if missing:
                        # Keep the real-model benchmark; the handoff will show which matcher/dispatcher did not fire.
                        say(f"GPU regression: missing dispatch markers: {missing}")
            elif args.phase == "gdp":
                test_env = dict(env, GGML_HIP_NEMO_FUSIONS="1", GGML_HIP_MMB_LOWBIT="1", GGML_HIP_NEMO_GDP="1",
                                GGML_HIP_NEMO_GDP_COLS="4", GGML_HIP_NEMO_GDP_WARPS="0")
                for device in dict.fromkeys(args.devices.split(",") + [args.draft_device]):
                    name = f"test-nemochonk-gdp-{device}"
                    say(f"GPU regression: {name}")
                    path = folder / f"{name}.log"
                    with path.open("wb") as log:
                        subprocess.run([str(binary.parent/"test-backend-ops"), "test", "-b", device, "-o", "NEMO_GDP"],
                                       cwd=ROOT, env=test_env, stdout=log, stderr=subprocess.STDOUT,
                                       timeout=600, check=True)
                    log_text = path.read_text(errors="replace")
                    expected = [f"Nemo HIP GDP: 64/128 columns, three steps ({v})" for v in
                                ("replay", "replay + fused state", "replay + fused pending", "no replay")]
                    missing = [marker for marker in expected if marker not in log_text]
                    report["tests"][name] = {"passed": not missing, "missing_dispatch_markers": missing}
                    save()
                    if missing:
                        raise RuntimeError(f"{name}: GDP dispatch missing: {missing}")
            elif args.phase == "native-gdp":
                # One device-default geometry per GPU; no repeat of the sweep.
                test_env = dict(env, GGML_HIP_NEMO_GDP="1", GGML_CUDA_DISABLE_FUSION="0")
                for key in ("GGML_HIP_NEMO_GDP_COLS", "GGML_HIP_NEMO_GDP_WARPS"):
                    test_env.pop(key, None)
                for device in dict.fromkeys(args.devices.split(",")):
                    name = f"test-nemochonk-native-gdp-{device}"
                    say(f"GPU regression: {name}")
                    path = folder / f"{name}.log"
                    with path.open("wb") as log:
                        subprocess.run([str(binary.parent/"test-nemochonk-gdp"), "--backend", device, "--native"],
                                       cwd=ROOT, env=test_env, stdout=log, stderr=subprocess.STDOUT,
                                       timeout=120, check=True)
                    log_text = path.read_text(errors="replace")
                    rows = [json.loads(line[len("GDP_JSON "):]) for line in log_text.splitlines() if line.startswith("GDP_JSON ")]
                    markers = [line for line in log_text.splitlines() if "Nemo HIP native GDP:" in line]
                    passed = ([row["tokens"] for row in rows] == [1, 4, 128, 1024] and
                              all(row["parity"] for row in rows) and
                              all(any(f"({kind})" in line for line in markers)
                                  for kind in ("replay", "replay + fused state", "replay + fused pending")))
                    report["tests"][name] = {"passed":passed, "measurements":rows, "markers":markers}
                    save()
                    if not passed:
                        raise RuntimeError(f"{name}: native GDP regression or dispatch missing")
            elif any(c.indexer_tile or c.indexer_backend_tile != 0 or c.sparse_min_kv != 0 for c in cases):
                for device in dict.fromkeys(args.devices.split(",") + [args.draft_device]):
                    name = f"test-nemochonk-indexer-{device}"
                    say(f"GPU regression: {name}")
                    with (folder/f"{name}.log").open("wb") as log:
                        subprocess.run([str(binary.parent/"test-nemochonk-indexer"), "--backend", device],
                                       cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,
                                       timeout=600,check=True)
                    report["tests"][name]="passed"
                    save()
        else:
            report["tests"]["skipped"]=True
        for case in cases:
            say(case.label)
            entry={"case":dataclasses.asdict(case),"status":"started"}
            report["cases"].append(entry)
            save()
            try:
                entry["result"]=run_case(args,env,binary,case,folder/case.label,cache/case.label)
                entry["status"]="ok"
            except Exception as error:
                entry.update(status="failed",error=f"{type(error).__name__}: {error}")
                say(entry["error"])
            finally:
                save()
        report["comparisons"]=compare_cases(report["cases"])
        report["indexer_comparisons"]=compare_indexers(report["cases"])
        if args.phase in ("optimize", "gdp", "native-gdp"):
            report["optimization_comparisons"] = compare_optimizations(report["cases"])
        if args.phase == "tune":
            report["tune_ranked"] = sorted([
                dict(case=e["case"], qualification=e["result"]["tune_qualification"],
                     cold=e["result"]["bench"]["cold"], warm=e["result"]["bench"]["warm"])
                for e in report["cases"] if e["status"] == "ok" and
                e["result"].get("tune_qualification", {}).get("qualified")],
                key=lambda e:e["cold"].get("prompt_per_second", 0), reverse=True)

        report["complete"]=all(e["status"]=="ok" for e in report["cases"])
        if args.restore_accept:
            report["complete"] = report["complete"] and all(
                e.get("result", {}).get("ssd_restore_accept", {}).get("complete") for e in report["cases"])
        if args.phase == "accept":
            report["complete"] = report["complete"] and all(
                e.get("result", {}).get("progressive", {}).get("complete") for e in report["cases"])
        if args.phase == "native-gdp":
            candidate = next((e.get("result") for e in report["cases"]
                              if e["case"].get("opt_variant") == "native-gdp-candidate" and e["status"] == "ok"), None)
            if candidate:
                comparisons = report.get("optimization_comparisons", [])
                report["native_gdp_qualification"] = {
                    "ssd_reuse": candidate["ssd"]["reuse_pass"],
                    "ssd_token_parity": candidate["ssd"]["same_warm_tokens"],
                    "compaction_reuse": candidate["compaction"]["reuse_pass"],
                    "compaction_completed": candidate["compaction"]["completed"],
                    "compaction_key_recovered": candidate["compaction"]["key_in_checkpoint"] and candidate["compaction"]["key_in_resumed"],
                    "fused_cache_stores": all(candidate["native_gdp_fusions"].values()),
                    "ab_token_parity": all(c[run]["same_greedy_tokens"] for c in comparisons for run in ("cold","warm")) if comparisons else None,
                }
                report["native_gdp_qualification"]["passed"] = all(report["native_gdp_qualification"].values())
                report["complete"] = report["complete"] and report["native_gdp_qualification"]["passed"]
        if args.phase == "tune":
            # A larger ubatch can be rejected without losing the useful
            # results; distinguish the sweep from a mandatory regression.
            report["complete"] = bool(report["tune_ranked"])
    except (Exception,KeyboardInterrupt) as error:
        report["error"]=f"{type(error).__name__}: {error}"
        say(report["error"])
    finally:
        save()
        say(f"Handoff: {archive(folder)}")
        say(f"SSD snapshots (not archived): {cache}")
    return 0 if report["complete"] else 1


if __name__=="__main__":
    sys.exit(main())
