#!/usr/bin/env python3
"""Compare the already-built merge runtimes across prompts, seeds and a restored long context."""

import argparse
from contextlib import contextmanager, nullcontext
import datetime
import hashlib
import json
import math
from pathlib import Path
import re
import shlex
import tempfile
import threading
import time

import completion_diagnose as diag
from rocm_build import ROOT, rocm_env
from rollback_ab import SLOT, encode, prepare_request

runner = diag.runner
VARIANTS = ("baseline", "candidate")
DRAFT_STATS = re.compile(
    r"statistics\s+draft-dflash2?:.*?#calls\(b,g,a\)\s*=\s*(\d+)\s+(\d+)\s+(\d+), "
    r"#gen drafts\s*=\s*(\d+),.*?#gen tokens\s*=\s*(\d+),\s*#acc tokens\s*=\s*(\d+)"
)


def launch_text(source, snapshot, draft_max):
    # The source A/B launchers point at the pinned runtime bundles, not the current build tree.
    if "LD_PRELOAD=" in source:
        raise ValueError("Expected the original, uninstrumented upstream A/B launcher")
    source, count = re.subn(r"(--slot-save-path\s+)(?:'[^']*'|\"[^\"]*\"|\S+)",
                            lambda m: m[1] + shlex.quote(str(snapshot)), source)
    if count != 1:
        raise ValueError("Expected a single --slot-save-path in the original launcher")
    source, count = re.subn(r"(--spec-draft-n-max\s+)\d+(?=\s|$)",
                            lambda m: m[1] + str(draft_max), source)
    if count != 1:
        raise ValueError("Expected a single --spec-draft-n-max in the original launcher")
    return source


def task_request(prompt, seed, max_tokens, *, greedy=False):
    request = dict(runner.MANUFACTURER_SAMPLING)
    request.update(messages=[{"role": "user", "content": prompt}], seed=seed,
                   max_tokens=max_tokens, cache_prompt=False, stream=False)
    if greedy:
        request.update(temperature=0.0, chat_template_kwargs={"enable_thinking": False})
    return request


def task_cases():
    # Different routing and generation workloads, plus answers with a machine-checkable oracle.
    performance = {
        "code-review": task_request(
            "Review this Python function: def dedup(xs): return list(set(xs)). "
            "The API must preserve encounter order and accept hashable values. "
            "Explain the bug, provide a replacement and describe its complexity and edge-case tests.", 42, 256),
        "architecture": task_request(
            "Design a write-through cache for a distributed job scheduler with idempotent retries. "
            "Discuss race conditions, invalidation, crash recovery and a concrete test strategy.", 43, 256),
    }
    problems = {
        "arithmetic": ("Four boxes contain seven screws each. Three screws are removed in total. "
                       'Return only a JSON object with the remaining count as an integer under the key "remaining".', {"remaining": 25}),
        "iteration": ('For Python code a = [3, 1, 3, 2]; r = list(dict.fromkeys(a)), '
                      'return only a JSON object with r as the value of the key "result".', {"result": [3, 1, 2]}),
        "queue": ('A FIFO queue initially contains [1, 2, 3]. Pop once, append 4, pop once, append 5. '
                  'Return only a JSON object with the resulting array as the value of the key "queue".', {"queue": [3, 4, 5]}),
    }
    quality = {name: (task_request(prompt, 42, 64, greedy=True), answer)
               for name, (prompt, answer) in problems.items()}
    return performance, quality


def answer_matches(path, expected):
    message = json.loads(path.read_text())["choices"][0]["message"]
    answer = (message.get("content") or "").strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", answer, re.S | re.I)
    try:
        actual = json.loads(fenced[1] if fenced else answer)
    except ValueError:
        return False
    # Canonical JSON also distinguishes booleans and floating-point values from integers.
    return json.dumps(actual, sort_keys=True) == json.dumps(expected, sort_keys=True)


def attach_rounds(log, results):
    """Match server-side draft statistics to measured completions without tracing kernels."""
    rows = [tuple(map(int, match.groups())) for match in DRAFT_STATS.finditer(log)]
    requests = [r for r in results if r["timings"].get("draft_n", 0) > 0]
    # Some server builds report statistics for the lifetime of the speculative context.
    # Validate both interpretations against the per-request HTTP counters before using them.
    deltas = [tuple(a - b for a, b in zip(row, previous))
              for row, previous in zip(rows, [(0,)*6, *rows[:-1]])]
    for candidate in (rows, deltas):
        candidate = [row for row in candidate if row[4] > 0]
        if len(candidate) != len(requests):
            continue
        if all(generated == accepted_calls == drafts and
               (draft_tokens, accepted_tokens) == (r["timings"]["draft_n"], r["timings"]["draft_n_accepted"])
               for (_, generated, accepted_calls, drafts, draft_tokens, accepted_tokens), r in zip(candidate, requests)):
            for row, result in zip(candidate, requests):
                result["verify_rounds"] = row[3]
            return True
    return False


@contextmanager
def observe_system(path):
    """Sample inexpensive Linux counters while the HTTP request is running."""
    paths = [Path("/proc/stat"), Path("/proc/vmstat"), Path("/proc/loadavg")]
    paths.extend(Path("/proc/pressure") / name for name in ("cpu", "io", "memory"))
    paths.extend(Path("/sys/class/drm").glob("card[0-9]*/device/gpu_busy_percent"))
    paths.extend(Path("/sys/class/drm").glob("card[0-9]*/device/mem_busy_percent"))
    stop = threading.Event()
    start = time.monotonic()

    def sample():
        with path.open("w") as log:
            while not stop.is_set():
                values = {}
                for counter in paths:
                    try:
                        value = counter.read_text().strip()
                    except OSError:
                        continue
                    if counter == Path("/proc/stat"):
                        value = "\n".join(line for line in value.splitlines() if
                                          line.startswith(("cpu ", "ctxt ", "procs_running ", "procs_blocked ")))
                    if counter == Path("/proc/vmstat"):
                        value = "\n".join(line for line in value.splitlines() if
                                          line.startswith(("pgmajfault ", "pswpin ", "pswpout ", "pgscan_direct", "pgsteal_direct")))
                    values[str(counter)] = value
                log.write(json.dumps(dict(elapsed_s=time.monotonic()-start, counters=values)) + "\n")
                log.flush()
                stop.wait(1.0)

    thread = threading.Thread(target=sample, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join(timeout=2.0)


def aggregate(results):
    tokens = sum(r["usage"]["completion_tokens"] for r in results)
    decode_ms = sum(r["timings"]["predicted_ms"] for r in results)
    prompt_tokens = sum(r["timings"]["prompt_n"] for r in results)
    prompt_ms = sum(r["timings"]["prompt_ms"] for r in results)
    draft_tokens = sum(r["timings"].get("draft_n", 0) for r in results)
    accepted = sum(r["timings"].get("draft_n_accepted", 0) for r in results)
    rounds = sum(r.get("verify_rounds", 0) for r in results)
    return dict(decode_tps=1000*tokens/decode_ms, prefill_tps=1000*prompt_tokens/prompt_ms,
                prompt_tokens=prompt_tokens, completion_tokens=tokens,
                draft_tokens=draft_tokens, accepted=accepted,
                acceptance=accepted/draft_tokens if draft_tokens else None,
                ms_per_verify=decode_ms/rounds if rounds and all("verify_rounds" in r for r in results) else None,
                verify_rounds=rounds if rounds else None,
                request_wall_s=sum(r["request_wall_s"] for r in results))


def summarize(pairs):
    # Keep matched workloads grouped by prompt and seed. Weight by total generated tokens.
    pooled = {v: aggregate([r for p in pairs for r in p[v].values()]) for v in VARIANTS}
    cases = {name: {v: aggregate([p[v][name] for p in pairs]) for v in VARIANTS} for name in pairs[0]["baseline"]}
    per_pair = [{v: aggregate(list(p[v].values())) for v in VARIANTS} for p in pairs]
    deltas = {key: [100*(p["candidate"][key]/p["baseline"][key] - 1) for p in per_pair
                    if p["candidate"][key] is not None and p["baseline"][key] is not None]
              for key in ("decode_tps", "prefill_tps", "ms_per_verify", "request_wall_s")}
    return dict(pooled=pooled, cases=cases, paired_delta_pct=deltas)


def print_summary(name, summary):
    left, right = (summary["pooled"][v] for v in VARIANTS)
    runner.say(f"{name}: Decode {left['decode_tps']:.2f} -> {right['decode_tps']:.2f} t/s, "
               f"Prefill {left['prefill_tps']:.2f} -> {right['prefill_tps']:.2f} t/s")
    if left["acceptance"] is not None:
        runner.say(f"{name}: Akzeptanz {left['accepted']}/{left['draft_tokens']} ({left['acceptance']:.1%}) -> "
                   f"{right['accepted']}/{right['draft_tokens']} ({right['acceptance']:.1%})")
    if left["ms_per_verify"] is not None and right["ms_per_verify"] is not None:
        runner.say(f"{name}: Verify {left['ms_per_verify']:.3f} -> {right['ms_per_verify']:.3f} ms/Runde "
                   f"({left['verify_rounds']} -> {right['verify_rounds']} Runden)")
    for case, values in summary["cases"].items():
        a, b = (values[v] for v in VARIANTS)
        acceptance = (f", Akzeptanz {a['acceptance']:.1%} -> {b['acceptance']:.1%}"
                      if a["acceptance"] is not None and b["acceptance"] is not None else "")
        runner.say(f"  {case}: Decode {a['decode_tps']:.2f} -> {b['decode_tps']:.2f} t/s{acceptance}")
    for metric, delta in summary["paired_delta_pct"].items():
        if delta:
            runner.say(f"  {metric}: Paar-Deltas [{min(delta):+.2f}%, {max(delta):+.2f}%]")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", required=True, type=Path, help="Original complete upstream_ab.py short run")
    parser.add_argument("--request", type=Path, default=ROOT / "moe-first-request.json")
    parser.add_argument("--pairs", type=int, default=2)
    parser.add_argument("--repeat-prefix", type=int, default=36)
    parser.add_argument("--min-context", type=int, default=98304)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--short-only", action="store_true")
    modes.add_argument("--confirm-architecture", action="store_true",
                       help="Repeat the short DFlash sequence, then repeat the architecture request twice")
    parser.add_argument("--repeat-architecture", action="store_true", help="Repeat architecture twice in the full short suite")
    parser.add_argument("--request-timeout", type=int, default=1800)
    args = parser.parse_args()
    if args.pairs < 2 or args.pairs % 2 or min(args.repeat_prefix, args.min_context, args.request_timeout) < 1:
        parser.error("Expected an even pair count >= 2 and positive context/timeout values")
    if runner.port_open():
        parser.error("Port 8080 muss frei sein")
    source = (ROOT / args.source_run.expanduser()).resolve()
    old = json.loads((source / "report.json").read_text())
    if not old.get("complete") or not old.get("pairs", {}).get("short"):
        parser.error("Expected a complete short upstream A/B run")
    original = dict(prepare_request(ROOT / args.request.expanduser(), 1, 128), cache_prompt=False)
    if hashlib.sha256(encode(original)).hexdigest() != old["request_sha256"]["short"]:
        parser.error("Request differs from the original A/B workload")
    builds = old["builds"]
    env = {k: v for k, v in rocm_env(Path(old["sdk"])).items()
           if not k.startswith(("LLAMA_SPEC_", "LLAMA_TARGET_TRACE_"))}
    launches = {v: (source / f"launch-{v}.fish").read_text() for v in VARIANTS}
    extra, quality = task_cases()
    short = {f"original-seed-{i}": dict(original, seed=(original["seed"] + i) % (2**32-1)) for i in range(3)}
    short.update(extra)
    long = prepare_request(ROOT / args.request.expanduser(), args.repeat_prefix, 256)
    cases = {"short-dflash": short, "short-target-only": {"original": dict(original, temperature=0.0)}}
    if args.confirm_architecture or args.repeat_architecture:
        # Keep the initial request order and expert-cache history from the acceptance test.
        short.update({f"architecture-repeat-{i}": dict(short["architecture"]) for i in (1, 2)})
    if args.confirm_architecture:
        cases = {"short-dflash": short}
    elif not args.short_only:
        cases["long-restored"] = {"original": long}
    out = ROOT / "results" / f"upstream-acceptance-ab-{datetime.datetime.now():%Y%m%d-%H%M%S-%f}"
    out.mkdir(parents=True)
    report = dict(complete=False, source_run=str(source), builds=builds, revisions=old["revisions"],
                  sdk=old["sdk"], cache_mib=old["cache_mib"], pairs={}, summary={},
                  quality={}, warmups={}, reviews=[], confirm_architecture=args.confirm_architecture, repeat_architecture=args.repeat_architecture, request_sha256={
                      case: {name: hashlib.sha256(encode(req)).hexdigest() for name, req in reqs.items()}
                      for case, reqs in cases.items()})
    timeout = args.request_timeout

    try:
        with tempfile.TemporaryDirectory(prefix="upstream-acceptance-slot-", dir=out.parent) as tmp:
            snapshot = Path(tmp)

            def run(variant, label, requests, *, draft_max, restored=False, seed_slot=False, check_quality=False):
                folder = out / label
                launcher = out / f"launch-{label}.fish"
                launcher.write_text(launch_text(launches[variant], snapshot, draft_max))
                measured, sequence = {}, []

                def send(name, request, min_cached=0, *, measurement=True):
                    observer = (observe_system(folder / f"{name}-system.jsonl")
                                if (args.confirm_architecture or args.repeat_architecture) and name.startswith("architecture") else nullcontext())
                    with observer:
                        result = runner.send_request(encode(request), folder / name, timeout, min_cached_tokens=min_cached)
                    t = result["timings"]
                    if measurement and (result["usage"]["completion_tokens"] <= 0 or t["predicted_ms"] <= 0 or
                            t["prompt_ms"] <= 0 or not math.isfinite(t["predicted_ms"])):
                        raise ValueError(f"{label}/{name}: ungültige Timing-Daten")
                    d, a = t.get("draft_n", 0), t.get("draft_n_accepted", 0)
                    if not 0 <= a <= d or (draft_max == 0 and d != 0):
                        raise ValueError(f"{label}/{name}: ungültige Draft-Zähler")
                    sequence.append(result)
                    runner.say(f"{label}/{name}: {runner.rate(result, 'decode')} t/s, "
                               f"Prompt {t['prompt_n']}, Cache {t.get('cache_n', 0)}, Draft {a}/{d}")
                    return result

                with diag.server(ROOT, folder, launcher, candidate=True, env=env, note="Upstream acceptance A/B"):
                    runner.require_runtime_build(json.loads((folder / "props.json").read_text()), builds[variant])
                    if seed_slot:
                        runner.say("Langen Kontext einmal auf Baseline aufbauen und Slot speichern")
                        # Use the same slot seed strategy as upstream_ab.py.
                        prefill = runner.send_request(encode(dict(long, max_tokens=1)), folder / "prefill",
                                                      timeout, save_response=False)
                        saved = diag.http(folder, "slot-save", "slots/0?action=save", SLOT)
                        if saved["n_saved"] < args.min_context:
                            raise ValueError(f"Nur {saved['n_saved']} Tokens gespeichert")
                        return dict(prefill=prefill, snapshot=saved)

                    if not restored:
                        # Warm expert and filesystem caches before timings; prompt reuse stays disabled.
                        report["warmups"][label] = send("prime", dict(original, max_tokens=128, cache_prompt=False))
                    for name, request in requests.items():
                        min_cached = 0
                        if restored:
                            saved = report["long_seed"]["snapshot"]["n_saved"]
                            info = diag.http(folder, f"restore-{name}", "slots/0?action=restore", SLOT)
                            if info["n_restored"] != saved:
                                raise ValueError("Restored slot does not match the baseline snapshot")
                            min_cached = max(args.min_context, (95*saved + 99)//100)
                        measured[name] = send(name, request, min_cached)
                        if draft_max and measured[name]["timings"].get("draft_n", 0) <= 0:
                            raise ValueError(f"{label}/{name}: keine DFlash-Drafts")

                    if check_quality:
                        report["quality"][variant] = {}
                        for name, (request, answer) in quality.items():
                            send(f"quality-{name}", request, measurement=False)
                            report["quality"][variant][name] = answer_matches(folder / f"quality-{name}/response.json", answer)
                        runner.say(f"{variant}: Kurzaufgaben {report['quality'][variant]}")

                log = (folder / "instrumented/trace.log").read_text(errors="replace")
                if draft_max and not attach_rounds(log, sequence):
                    runner.say(f"{label}: Verify-Zähler nicht eindeutig zuordenbar; Durchsatzwerte bleiben verfügbar")
                    report["reviews"].append(f"{label}: verify statistics unavailable")
                runner.json_write(folder / "measurements.json", measured)
                return measured

            # Prewarm the OS file cache before the alternating pairs, separately from GPU-cache warmup.
            run("baseline", "file-prime", {"original": original}, draft_max=3)
            for case, requests in cases.items():
                restored = case == "long-restored"
                draft_max = 0 if case == "short-target-only" else 3
                if restored:
                    report["long_seed"] = run("baseline", "long-seed", {}, draft_max=3, seed_slot=True)
                pairs = report["pairs"][case] = []
                for i in range(args.pairs):
                    order = VARIANTS if i % 2 == 0 else VARIANTS[::-1]
                    pair = {"order": order}
                    pairs.append(pair)
                    runner.say(f"{case} Paar {i+1}: {' -> '.join(order)}")
                    for variant in order:
                        pair[variant] = run(variant, f"{case}-{i+1:02d}-{variant}", requests,
                                             draft_max=draft_max, restored=restored,
                                             check_quality=case == "short-dflash" and variant not in report["quality"])
                    for name in requests:
                        a, b = (pair[v][name] for v in VARIANTS)
                        if (a["usage"]["prompt_tokens"], a["timings"].get("cache_n", 0)) != (
                                b["usage"]["prompt_tokens"], b["timings"].get("cache_n", 0)):
                            report["reviews"].append(f"{case}/{i+1}/{name}: prompt or cache reuse differs")
                    runner.json_write(out / "report.json", report)
                summary = report["summary"][case] = summarize(pairs)
                print_summary(case, summary)
                delta = summary["paired_delta_pct"]["decode_tps"]
                if delta and max(delta) < -10:
                    report["reviews"].append(f"{case}: decode >10% slower in every pair")
                if not restored and max(summary["paired_delta_pct"]["prefill_tps"]) < -10:
                    report["reviews"].append(f"{case}: prefill >10% slower in every pair")

        for variant, results in report["quality"].items():
            for name, passed in results.items():
                if not passed:
                    report["reviews"].append(f"{variant}: quality case {name} failed")
        report["complete"] = True
    except (Exception, KeyboardInterrupt) as error:
        report["error"] = f"{type(error).__name__}: {error}"
        runner.say(report["error"])
    finally:
        for review in report["reviews"]:
            runner.say(f"Prüfen: {review}")
        runner.json_write(out / "report.json", report)
        runner.say(f"Handoff: {runner.archive_suite(out)}")
    return 0 if report["complete"] and not report["reviews"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
