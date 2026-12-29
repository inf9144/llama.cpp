#!/usr/bin/env python3
"""Compare codex-compat and the upstream merge on the same ROCm workload."""
import argparse
import datetime
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import subprocess
import tempfile
import sys
import time

import completion_diagnose as diag
from gdn_ab import build_pair, git
from rocm_build import ROOT, SDK, build_lock, build_targets, rocm_env
from rollback_ab import SLOT, encode, launcher, prepare_request

runner = diag.runner
BASELINE = "2f51f0e92e11302293d388d3813923589f99de4d"
UPSTREAM = "01d62f13256f522b29bf8e6c3ad4638a2f79395b"
VARIANTS = ("baseline", "candidate")


def summarize(pairs, phase):
    rows = [[pair[variant][phase] for variant in VARIANTS] for pair in pairs]

    def signature(result):
        t = result["timings"]
        return (result["content_sha256"], result["usage"]["prompt_tokens"], result["usage"]["completion_tokens"],
                t["cache_n"], t["prompt_n"], t["draft_n"], t["draft_n_accepted"])

    def compare(values):
        if any(not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0
               for row in values for value in row):
            raise ValueError(f"{phase}: ungültiger Messwert")
        return {
            "median": {variant: statistics.median(row[i] for row in values) for i, variant in enumerate(VARIANTS)},
            "paired_delta_pct": [100*(b/a - 1) for a, b in values],
        }

    summary = {"same_workload": len({signature(r) for row in rows for r in row}) == 1}
    for key in ("prompt_ms", "predicted_ms", "request_wall_s"):
        summary[key] = compare([[r[key] if key in r else r["timings"][key] for r in row] for row in rows])
    for kind in ("prefill", "decode"):
        summary[f"{kind}_tps"] = compare([[runner.rate(r, kind) for r in row] for row in rows])
    return summary


def check_answer(folder, timeout):
    request = {
        **runner.MANUFACTURER_SAMPLING,
        "messages": [{"role": "user", "content": "There are four boxes of seven screws each. "
                      "Three screws are removed in total. How many screws are left? "
                      'Return only a JSON object with the key "remaining" and an integer value.'}],
        "chat_template_kwargs": {"enable_thinking": False},
        "seed": 42, "temperature": 0.0, "max_tokens": 64, "cache_prompt": False, "stream": False,
    }
    runner.send_request(encode(request), folder, timeout)
    data = json.loads((folder / "response.json").read_text())
    answer = (data["choices"][0]["message"].get("content") or "").strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", answer, re.S | re.I)
    try:
        value = json.loads(fenced[1] if fenced else answer)
    except ValueError:
        return False
    return isinstance(value, dict) and value == {"remaining": 25} and type(value["remaining"]) is int


def check_kernels(directory, revision, env, jobs, out, report, start_at=None):
    source = directory / "source"
    build = directory / "build"
    if git(source, "status", "--porcelain") or git(source, "branch", "--show-current"):
        raise ValueError(f"{source} muss ein sauberer, separater Worktree ohne aktiven Branch sein.")
    if git(source, "rev-parse", "HEAD") != revision:
        subprocess.run(["git", "-C", str(source), "checkout", "--detach", revision], check=True)
    gpu_tests = ("test-moe-stream", "test-hip-mmf-thin", "test-hip-mmvq-moe", "test-hip-mmvq-pair", "test-qsa-select")
    tests = [(name, ["--backend", device], f"{name}-{device}")
             for device in ("ROCm0", "ROCm1") for name in gpu_tests]
    tests.extend([
        ("test-backend-ops", ["--check-groups"], "backend-test-groups"),
        ("test-llama-archs", ["--test-moe-cache-prefill", "-s", "42"], "moe-cache-prefill"),
        ("test-llama-archs", ["--test-qsa-sparse", "-s", "42"], "qsa-sparse"),
        ("test-qwen38-codex-template", [], "qwen38-codex-template"),
        ("test-arg-parser", [], "arg-parser"),
        ("test-prompt-cache-ssd", [], "prompt-cache-ssd"),
        ("test-server-component", ["server_prompt_cache_disk"], "prompt-cache-disk"),
        ("test-llama-archs", ["-a", "inkling2_loop", "-s", "42"], "looped-expert-cache"),
        ("test-alloc", [], "alloc-shared-buffers"),
        ("test-llama-archs", ["--test-dflash-device-inputs", "-b", "ROCm0", "-s", "42"], "dflash-device-inputs-ROCm0"),
        ("test-llama-archs", ["--test-dflash-device-inputs", "-b", "ROCm1", "-s", "42"], "dflash-device-inputs-ROCm1"),
    ])
    tests.extend(
        (name, options, f"{label}-{device}")
        for device in ("ROCm0", "ROCm1")
        for name, options, label in [
            ("test-moe-cache-ops", ["--backend", device], "moe-cache-ops"),
            ("test-backend-ops", ["test", "-b", device, "-o", "GATED_DELTA_NET,SSM_CONV", "-p", "bf16"], "bf16-gdn-ssm"),
            ("test-backend-ops", ["test", "-b", device, "-o", "MUL_MAT_VERIFY_GLU"], "mmvq-verify-glu"),
        ]
    )
    if start_at is not None:
        first = next((i for i, (_, _, label) in enumerate(tests) if label == start_at), None)
        if first is None:
            raise ValueError(f"Unbekannter Kerneltest: {start_at}")
        for _, _, label in tests[:first]:
            report[label] = "skipped"
            runner.say(f"{label}: übersprungen (vorheriger Lauf)")
        tests = tests[first:]
    targets = tuple(dict.fromkeys(name for name, _, _ in tests))
    build_targets(source, build, env, jobs, False, targets,
                  extra=("-DLLAMA_BUILD_TOOLS=ON", "-DLLAMA_BUILD_SERVER=ON", "-DLLAMA_BUILD_TESTS=ON",
                         "-DLLAMA_BUILD_UI=OFF", "-DLLAMA_USE_PREBUILT_UI=OFF"), log=out / "build.log")
    for name, options, label in tests:
        logfile = out / f"{label}.log"
        report[label] = "started"
        runner.say(f"GPU/Kompatibilitätstest {label}: {logfile}")
        # The benchmark targets the two gfx11 cards, not the integrated GPU.
        test_env = dict(env, HIP_VISIBLE_DEVICES="0,1") if label == "looped-expert-cache" else env
        with logfile.open("w") as log:
            subprocess.run([str(build / "bin" / name), *options], cwd=source, env=test_env,
                           stdout=log, stderr=subprocess.STDOUT, check=True, timeout=600)
        report[label] = "passed"
        runner.say(f"{label}: OK")


def main():
    started = time.monotonic()
    started_at = datetime.datetime.now().astimezone().isoformat()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rocm", type=Path, default=SDK)
    parser.add_argument("--build-dir", type=Path, default=ROOT / "build-rocm-upstream-ab-20261229")
    parser.add_argument("--jobs", type=int, default=28)
    parser.add_argument("--pairs", type=int, default=2, help="Gerade Anzahl A/B-Paare pro Fall")
    parser.add_argument("--case", choices=("both", "short", "long"), default="both")
    parser.add_argument("--launcher", type=Path, default=ROOT / "moe-server-reference.fish")
    parser.add_argument("--request", type=Path, default=ROOT / "moe-first-request.json")
    parser.add_argument("--long-request", type=Path, help="Optionaler langer Chat-Request statt synthetischer Wiederholung")
    parser.add_argument("--repeat-prefix", type=int, help="Wiederholungen für langen Kontext (Standard 36, mit --long-request 1)")
    parser.add_argument("--min-context", type=int, default=98304)
    parser.add_argument("--cache-mib", default="15600,10800")
    parser.add_argument("--request-timeout", type=int, default=1800)
    parser.add_argument("--check-merge", action="store_true", help="Kerneltests und breiter DFlash-/Target-A/B nach kurzem A/B")
    parser.add_argument("--check-from", help="Kerneltests ab diesem Namen fortsetzen; frühere Tests werden als übersprungen protokolliert")
    args = parser.parse_args()
    if args.check_from and not args.check_merge:
        parser.error("--check-from benötigt --check-merge")
    if args.check_merge and args.case == "long":
        parser.error("--check-merge benötigt --case short oder both")
    if (args.pairs < 2 or args.pairs % 2 or args.jobs < 1 or args.min_context < 1 or args.request_timeout < 1 or
            (args.repeat_prefix is not None and args.repeat_prefix < 1) or
            not re.fullmatch(r"[1-9]\d*,[1-9]\d*", args.cache_mib)):
        parser.error("Gerade Paarzahl ab 2 und positive Budgets, Kontextgrenzen und Build-Parameter erforderlich")
    if runner.port_open():
        parser.error("Port 8080 muss für den Benchmark frei sein")

    runner.say(f"Benchmark gestartet (bis zu {args.jobs} parallele Build-Jobs)")
    cases = ("short", "long") if args.case == "both" else (args.case,)
    budget = tuple(map(int, args.cache_mib.split(",")))
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    out = ROOT / "results" / f"upstream-ab-{stamp}"
    out.mkdir(parents=True)
    report: dict = dict(complete=False, upstream=UPSTREAM, cache_mib=budget, pairs={}, summary={},
                        answer_check={}, review=[], started_at=started_at, timing={})
    try:
        source = args.launcher.read_text()
        requests = {}
        if "short" in cases:
            requests["short"] = dict(prepare_request(args.request, 1, 128), cache_prompt=False)
        if "long" in cases:
            repeat = args.repeat_prefix or (1 if args.long_request else 36)
            requests["long"] = prepare_request(args.long_request or args.request, repeat, 256)
        revisions = dict(baseline=BASELINE, candidate=git(ROOT, "rev-parse", "HEAD"))
        report["revisions"] = revisions
        for ancestor in (BASELINE, UPSTREAM):
            subprocess.run(["git", "-C", str(ROOT), "merge-base", "--is-ancestor", ancestor, revisions["candidate"]],
                           check=True)
        env = rocm_env(args.rocm)
        directory = args.build_dir.resolve()
        with build_lock(directory):
            build_started = time.monotonic()
            runner.say("Server-Builds vorbereiten")
            binaries, builds = build_pair(directory, env, args.jobs, revisions=revisions, reuse_baseline=True,
                                          build_log=out / "build.log")
            report["timing"]["server_build_s"] = time.monotonic() - build_started
            runner.say(f"Server-Builds bereit nach {report['timing']['server_build_s']:.1f} s")
            if args.check_merge:
                report["kernel_checks"] = {}
                check_kernels(directory, revisions["candidate"], env, args.jobs, out, report["kernel_checks"], args.check_from)
        payloads = {name: encode(req) for name, req in requests.items()}
        report.update(builds=builds, sdk=env["ROCM_PATH"],
                      request_sha256={k: hashlib.sha256(v).hexdigest() for k, v in payloads.items()})

        with tempfile.TemporaryDirectory(prefix="upstream-ab-slot-", dir=out.parent) as tmp:
            snapshot = Path(tmp)
            launches = {v: out / f"launch-{v}.fish" for v in VARIANTS}
            for v in VARIANTS:
                launches[v].write_text(launcher(source, binaries[v], budget, snapshot))

            def run(case, variant, folder, *, seed=False, measure=True):
                with diag.server(ROOT, folder, launches[variant], candidate=True, env=env, note="Upstream merge A/B"):
                    runner.require_runtime_build(json.loads((folder / "props.json").read_text()), builds[variant])
                    if seed:
                        result = runner.send_request(encode(dict(requests["long"], max_tokens=1)), folder / "prefill",
                                                     args.request_timeout, save_response=False)
                        saved = diag.http(folder, "slot-save", "slots/0?action=save", SLOT)
                        if saved["n_saved"] < args.min_context:
                            raise ValueError(f"Nur {saved['n_saved']} Tokens gespeichert. --repeat-prefix erhöhen.")
                        return dict(prefill=result, snapshot=saved)

                    phases = ("cold", "warm") if case == "short" else ("restored",)
                    min_cached = 0
                    if case == "long":
                        saved = report["long_seed"]["snapshot"]["n_saved"]
                        restored = diag.http(folder, "slot-restore", "slots/0?action=restore", SLOT)
                        if restored["n_restored"] != saved:
                            raise ValueError(f"{variant}: restaurierter Slot passt nicht zum Seed-Slot")
                        min_cached = max(args.min_context, (95*saved + 99)//100)

                    results = {}
                    for phase in phases:
                        r = results[phase] = runner.send_request(payloads[case], folder / phase, args.request_timeout,
                                                                 min_cached_tokens=min_cached, save_response=measure)
                        t = r["timings"]
                        if not (r["usage"].get("completion_tokens", 0) > 0 and
                                0 <= t.get("draft_n_accepted", -1) <= t.get("draft_n", -1) and t["draft_n"] > 0):
                            raise ValueError(f"{folder.name}/{phase}: keine Completion oder ungültige DFlash-Zähler")
                        runner.say(f"{folder.name}/{phase}: Prefill {runner.rate(r, 'prefill')} t/s, "
                                   f"Decode {runner.rate(r, 'decode')} t/s, "
                                   f"Cache {t.get('cache_n', 0)}, Draft {t.get('draft_n_accepted')}/{t.get('draft_n')}")
                    if case == "long":
                        # Token reuse alone does not prove that the DFlash checkpoint and live KV
                        # state survived the cross-version restore.
                        trace = (folder / "instrumented/trace.log").read_text(errors="replace")
                        restored_draft = ("restored the draft state" in trace and
                                          "does not match the draft context - dropped" not in trace)
                        results["restored"]["draft_state_restored"] = restored_draft
                        runner.say(f"{folder.name}: Draft-State {'restauriert' if restored_draft else 'FEHLT'}")
                        if not restored_draft:
                            report["review"].append(f"{folder.name}: Draft-State nicht vollständig restauriert")
                    if measure and variant not in report["answer_check"]:
                        passed = check_answer(folder / "answer-check", args.request_timeout)
                        report["answer_check"][variant] = passed
                        runner.say(f"{variant}: Kurzaufgabe {'bestanden' if passed else 'abweichend'}")
                        if not passed:
                            report["review"].append(f"{variant}: Kurzaufgabe abweichend")
                    return results

            for case in cases:
                if case == "short":
                    runner.say("Dateicache mit einem Referenzlauf vorwärmen")
                    run(case, "baseline", out / "prime", measure=False)
                else:
                    runner.say("Langen Kontext einmal auf der Baseline aufbauen und Slot 0 speichern")
                    report["long_seed"] = run(case, "baseline", out / "long-seed", seed=True)

                pairs = report["pairs"][case] = []
                for i in range(args.pairs):
                    order = VARIANTS if i % 2 == 0 else VARIANTS[::-1]
                    runner.say(f"{case} Paar {i+1}: {' -> '.join(order)}")
                    pair: dict = {"order": order}
                    pairs.append(pair)
                    for variant in order:
                        pair[variant] = run(case, variant, out / f"{case}-{i+1:02d}-{variant}")

                for phase in pairs[0]["baseline"]:
                    metrics = report["summary"][phase] = summarize(pairs, phase)
                    if not metrics["same_workload"]:
                        runner.say(f"{phase}: Durchsatz mit abweichenden Antworten, Prompt-Reuse oder DFlash-Zählern")
                    for kind in ("prefill", "decode"):
                        rate = metrics[f"{kind}_tps"]["median"]
                        delta = metrics[f"{kind}_tps"]["paired_delta_pct"]
                        print(f"{phase} {kind} Median {rate['baseline']:.2f} -> {rate['candidate']:.2f} t/s, "
                              f"Paar-Deltas [{min(delta):+.2f}%, {max(delta):+.2f}%]")
                        if max(delta) < -10 and (kind == "decode" or phase != "restored"):
                            report["review"].append(f"{phase} {kind}: über 10% langsamer in jedem Paar")
                    for key in ("prompt_ms", "predicted_ms", "request_wall_s"):
                        delta = metrics[key]["paired_delta_pct"]
                        print(f"  {key} {statistics.median(delta):+.2f}% [{min(delta):+.2f}%, {max(delta):+.2f}%]")

        report["complete"] = True
        if report["review"]:
            for item in report["review"]:
                runner.say(f"Prüfen: {item}")
    except (Exception, KeyboardInterrupt) as error:
        report["error"] = f"{type(error).__name__} {error}"
        runner.say(report["error"])
    report["timing"]["primary_run_s"] = time.monotonic() - started
    runner.json_write(out / "report.json", report)
    print(f"Handoff-Archiv {runner.archive_suite(out)}")
    status = 0 if report["complete"] and not report["review"] else 1
    if report["complete"] and args.check_merge:
        extra = subprocess.run([sys.executable, str(ROOT / "scripts/moe-measure/upstream_acceptance_ab.py"),
                                "--source-run", str(out), "--request", str(args.request), "--pairs", str(args.pairs),
                                "--request-timeout", str(args.request_timeout), "--short-only", "--repeat-architecture"])
        status = status or extra.returncode
    runner.say(f"Gesamtlaufzeit: {time.monotonic() - started:.1f} s")
    return status


if __name__ == "__main__":
    raise SystemExit(main())
