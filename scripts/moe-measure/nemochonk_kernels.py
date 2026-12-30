#!/usr/bin/env python3
"""Model-free NemoChonk indexer/attention crossover and allocator handoff."""
from __future__ import annotations

import argparse
import datetime as dt
import os
from pathlib import Path
import subprocess
import sys
import time

from rocm_build import ROOT, SDK, build_targets, rocm_env
from nemochonk_ab import archive, git, memory_sample, say, sha, write_json

TARGET = "test-nemochonk-indexer"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rocm", type=Path, default=SDK)
    parser.add_argument("--build-dir", type=Path, default=ROOT / "build-rocm-nemochonk")
    parser.add_argument("--devices", default="ROCm0,ROCm1")
    parser.add_argument("--jobs", type=int, default=28)
    parser.add_argument("--output", type=Path, default=ROOT / "bench-results")
    parser.add_argument("--skip-build", action="store_true", help="Reuse an already built test binary (same revision)")
    parser.add_argument("--timeout", type=int, default=900, help="Per device timeout, seconds")
    args = parser.parse_args()
    if args.jobs <= 0 or args.timeout <= 0 or not all(args.devices.split(",")):
        parser.error("invalid jobs, timeout or device list")
    devices = list(dict.fromkeys(["CPU"] + args.devices.split(",")))
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    folder = (args.output / f"nemochonk-kernels-{stamp}-{os.getpid()}").resolve()
    folder.mkdir(parents=True)
    binary = args.build_dir.resolve() / "bin" / TARGET
    report = {
        "revision": git("rev-parse", "HEAD"), "dirty": git("status", "--short"),
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "results": {}, "complete": False,
        "method": "No model. Exact top-k and filtered ID sets; sparse FA timing includes backend filter/sort; target-depth combined graphs include ranking.",
    }

    def save():
        write_json(folder / "report.json", report)

    try:
        env = rocm_env(args.rocm)
        env.update(GGML_ROCM_MALLOC_STAGE_POOL="1", GGML_ROCM_MALLOC_STAGE_POOL_MIB="512")
        env.pop("GGML_ROCM_MALLOC_STAGE_POOL_TENSOR", None)
        report["env"] = {k: v for k, v in env.items() if k.startswith(("HSA_", "GGML_", "HIP_VISIBLE_DEVICES", "ROCM_PATH"))}
        report["memory_before"] = memory_sample()
        save()
        if not args.skip_build:
            build_targets(ROOT, args.build_dir.resolve(), env, args.jobs, False, (TARGET,),
                          extra=("-DLLAMA_BUILD_TOOLS=ON", "-DLLAMA_BUILD_SERVER=ON", "-DLLAMA_BUILD_TESTS=ON",
                                 "-DLLAMA_BUILD_UI=OFF", "-DLLAMA_USE_PREBUILT_UI=OFF"),
                          log=folder / "build.log")
        report["binary"] = {"path": str(binary), "sha256": sha(binary)}
        for dev in devices:
            say(f"Kernel crossover: {dev} (kein GGUF, kein Context-Fill)")
            result = {"status": "started", "device": dev, "memory_before": memory_sample()}
            report["results"][dev] = result
            save()
            started = time.monotonic()
            try:
                # Preserve all output, but show useful measurements immediately.
                with (folder / f"{dev}.log").open("wb") as log:
                    subprocess.run([str(binary), "--backend", dev, "--bench"], cwd=ROOT, env=env,
                                   stdout=log, stderr=subprocess.STDOUT, check=True, timeout=args.timeout)
                lines = (folder / f"{dev}.log").read_text(errors="replace").splitlines()
                rows = [line for line in lines if line.startswith(("INDEXER ", "ATTENTION ", "COMBINED ", "reserve-only backend-local"))]
                result.update(status="ok", measurements=rows,
                              sparse_parity_failures=[line for line in rows if "parity=0" in line])
                for line in rows:
                    print(line, flush=True)
                # Ten practical crossover shapes and a short-visible-cell case.
                expected = 2 if dev == "CPU" else 11
                if sum(line.startswith("ATTENTION ") for line in rows) != expected or sum(
                        line.startswith("INDEXER ") for line in rows) != expected:
                    raise RuntimeError(f"{dev}: incomplete kernel matrix, inspect log")
                if sum(line.startswith("COMBINED ") for line in rows) != (1 if dev == "CPU" else 2):
                    raise RuntimeError(f"{dev}: incomplete combined graph matrix")
                if result["sparse_parity_failures"]:
                    raise RuntimeError(f"{dev}: sparse parity failed; do not activate in model")
            except Exception as error:
                result.update(status="failed", error=f"{type(error).__name__}: {error}")
                say(result["error"])
            finally:
                result.update(elapsed_s=time.monotonic() - started, memory_after=memory_sample())
                save()
        report["complete"] = all(report["results"].get(d, {}).get("status") == "ok" for d in devices)
    except (Exception, KeyboardInterrupt) as error:
        report["error"] = f"{type(error).__name__}: {error}"
        say(report["error"])
    finally:
        save()
        say(f"Handoff: {archive(folder)}")
    return 0 if report["complete"] else 1


if __name__ == "__main__":
    sys.exit(main())
