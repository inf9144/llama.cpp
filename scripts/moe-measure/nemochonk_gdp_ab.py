#!/usr/bin/env python3
"""Model-free GDP block geometry crossover, with paired CPU-visible GPU graph timings."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
from pathlib import Path
import subprocess
import time

from rocm_build import ROOT, SDK, rocm_env, build_targets
from nemochonk_ab import archive, git, say, sha, write_json

TARGET = "test-nemochonk-gdp"
# (state columns per wave, waves per CTA; zero selects original auto policy).
CONFIGS = ((4, 0), (4, 1), (4, 2), (2, 2), (2, 4), (1, 4))
TOKENS = (1, 4, 128, 1024)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rocm", type=Path, default=SDK)
    parser.add_argument("--build-dir", type=Path, default=ROOT / "build-rocm-nemochonk")
    parser.add_argument("--devices", default="ROCm0,ROCm1")
    parser.add_argument("--jobs", type=int, default=28)
    parser.add_argument("--output", type=Path, default=ROOT / "bench-results")
    parser.add_argument("--skip-build", action="store_true")
    parser.add_argument("--native", action="store_true", help="Compare native rectangular GDP with both full-width and padded GDP")
    parser.add_argument("--timeout", type=int, default=120, help="Seconds per GPU/configuration")
    args = parser.parse_args()
    devices = list(dict.fromkeys(args.devices.split(",")))
    if args.jobs <= 0 or args.timeout <= 0 or not devices or any(not dev.startswith("ROCm") for dev in devices):
        parser.error("specify ROCm devices, positive jobs and timeout")
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    kind = "native-kernels" if args.native else "kernels"
    folder = (args.output / f"nemochonk-gdp-{kind}-{stamp}-{os.getpid()}").resolve()
    folder.mkdir(parents=True)
    binary = args.build_dir.resolve() / "bin" / TARGET
    report = {
        "revision": git("rev-parse", "HEAD"), "dirty": git("status", "--short"),
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "configs": CONFIGS, "results": [], "complete": False,
        "method": "Each candidate is compared with an unannotated full-width baseline in the same process, with identical initialized tensors and separate cache destinations. Both graphs warm up; five paired timing blocks alternate order. No model or context fill.",
    }

    if args.native:
        report["method"] += " Native GDP also compares against the previous padded candidate in the same process, and tests replay boundaries, explicit commit and unfused stores. Packing is outside timing."

    def save():
        write_json(folder / "report.json", report)

    try:
        env = rocm_env(args.rocm)
        env.pop("GGML_CUDA_DISABLE_GRAPHS", None)
        env["GGML_CUDA_DISABLE_FUSION"] = "0"
        env["GGML_HIP_NEMO_GDP"] = "1"
        report["env"] = {k: v for k, v in env.items() if k.startswith(("HSA_", "GGML_", "HIP_VISIBLE_DEVICES", "ROCM_PATH"))}
        save()
        if not args.skip_build:
            build_targets(ROOT, args.build_dir.resolve(), env, args.jobs, False, (TARGET,),
                          extra=("-DLLAMA_BUILD_TOOLS=ON", "-DLLAMA_BUILD_SERVER=ON", "-DLLAMA_BUILD_TESTS=ON",
                                 "-DLLAMA_BUILD_UI=OFF", "-DLLAMA_USE_PREBUILT_UI=OFF"), log=folder/"build.log")
        report["binary"] = {"path": str(binary), "sha256": sha(binary)}
        for dev in devices:
            # Reverse sweep order on second GPU; each point has its own paired baseline.
            order = CONFIGS if devices.index(dev) % 2 == 0 else CONFIGS[::-1]
            for cols, warps in order:
                label = f"{dev}-c{cols}-w{warps}"
                say(f"{label} (kein GGUF, kein Context-Fill)")
                started = time.monotonic()
                result = {"device":dev, "cols":cols, "warps":warps, "status":"started"}
                report["results"].append(result)
                save()
                log_path = folder/f"{label}.log"
                try:
                    local = dict(env, GGML_HIP_NEMO_GDP_COLS=str(cols), GGML_HIP_NEMO_GDP_WARPS=str(warps))
                    with log_path.open("wb") as log:
                        subprocess.run([str(binary), "--backend", dev] + (["--native"] if args.native else []), cwd=ROOT, env=local, stdout=log,
                                       stderr=subprocess.STDOUT, check=True, timeout=args.timeout)
                    lines = log_path.read_text(errors="replace").splitlines()
                    markers = [line for line in lines if "Nemo HIP GDP:" in line or "Nemo HIP native GDP:" in line]
                    rows = [json.loads(line[len("GDP_JSON "):]) for line in lines if line.startswith("GDP_JSON ")]
                    result.update(markers=markers, measurements=rows)
                    expected = [f"({kind}), cols={cols} warps={warps}" for kind in
                                ("replay + fused pending", "replay + fused state")]
                    paths = [("Nemo HIP GDP:", expected)]
                    if args.native:
                        paths.append(("Nemo HIP native GDP:", expected + [f"(replay), cols={cols} warps={warps}"]))
                    if any(not any(prefix in line and marker in line for line in markers)
                           for prefix, patterns in paths for marker in patterns):
                        raise RuntimeError("expected GDP dispatch/fusion markers missing; inspect log")
                    if [row["tokens"] for row in rows] != list(TOKENS) or not all(row["parity"] for row in rows):
                        raise RuntimeError("incomplete or non-parity timing matrix")
                    if args.native and not all(row.get("padded_us", 0) > 0 and row.get("speedup_vs_padded", 0) > 0 for row in rows):
                        raise RuntimeError("native/padded comparison missing")
                    result["status"] = "ok"
                    for row in rows:
                        if args.native:
                            print(f"  {row['tokens']:4d} tokens: {row['baseline_us']:9.2f} -> {row['padded_us']:9.2f} -> "
                                  f"{row['candidate_us']:9.2f} us, {row['speedup']:.3f}x vs GDN, "
                                  f"{row['speedup_vs_padded']:.3f}x vs padded, nmse={row['nmse']:.3g}", flush=True)
                        else:
                            print(f"  {row['tokens']:4d} tokens: {row['baseline_us']:9.2f} -> {row['candidate_us']:9.2f} us, "
                                  f"{row['speedup']:.3f}x, nmse={row['nmse']:.3g}", flush=True)
                except (Exception, KeyboardInterrupt) as error:
                    result.update(status="failed", error=f"{type(error).__name__}: {error}")
                    say(result["error"])
                    if isinstance(error, KeyboardInterrupt):
                        raise
                finally:
                    result["elapsed_s"] = time.monotonic()-started
                    save()
        report["complete"] = all(r["status"] == "ok" for r in report["results"]) and len(report["results"]) == len(devices)*len(CONFIGS)
        report["best"] = []
        for dev in devices:
            for n in TOKENS:
                rows = [(r, m) for r in report["results"] if r["device"] == dev and r["status"] == "ok"
                        for m in r["measurements"] if m["tokens"] == n]
                if not rows:
                    continue
                r, m = max(rows, key=lambda x: x[1]["speedup"])
                best = {"device":dev,"tokens":n,"cols":r["cols"],"warps":r["warps"],"speedup":m["speedup"]}
                if args.native:
                    best["speedup_vs_padded"] = m["speedup_vs_padded"]
                report["best"].append(best)
                suffix = f" ({m['speedup_vs_padded']:.3f}x vs padded)" if args.native else ""
                say(f"Best {dev}/{n}: c{r['cols']}/w{r['warps']} {m['speedup']:.3f}x{suffix}")
    except (Exception, KeyboardInterrupt) as error:
        report["error"] = f"{type(error).__name__}: {error}"
        say(report["error"])
    finally:
        save()
        say(f"Handoff: {archive(folder)}")
    return 0 if report["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
