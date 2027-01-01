#!/usr/bin/env python3
"""Measure a running llama-server: CPU vs transient GPU vision, no long context fill."""
import argparse
import base64
import datetime as dt
import hashlib
import json
import mimetypes
import os
from pathlib import Path
import re
import struct
import tarfile
import threading
import time
import urllib.error
import urllib.request
import zlib

from nemochonk_ab import ROOT, git, memory_sample, say, write_json

MIB = 1024**2
LOG_PATTERN = re.compile(
    r"mtmd dynamic:|mtmd_batch_encode_streamed_vision:|mtmd_prepare_streamed_vision:|mtmd_batch_streamed_vision_estimate:|mtmd batch encode ended:|encoding mtmd batch|"
    r"decoding image batch|image decoded|graph replans \(|graph reallocs =|"
    r"graph reallocation:|prompt eval time|eval time =|"
    r"compute buffer size|output buffer size|failed to (?:allocate|reserve|restore|encode)|"
    r"CUDA error|HIP error|out of memory", re.IGNORECASE)
ENCODE_PATTERN = re.compile(r"mtmd batch encode ended: ([\d.]+) ms, status=(-?\d+)")
REPLAN_PATTERN = re.compile(
    r"graph replans \((target|draft)\): count=(\d+) growth=(\d+) reserve_ms=([\d.]+)")


def png(width, height):
    """Four color quadrants, with visible grid lines, no external image dependencies."""
    colors = ((220, 40, 35), (30, 180, 60), (45, 80, 225), (240, 200, 30))
    black = bytes((22, 22, 22))
    data = bytearray()
    for y in range(height):
        data.append(0)
        for x in range(width):
            idx = (2 if y >= height // 2 else 0) + (1 if x >= width // 2 else 0)
            data.extend(black if x % 128 < 2 or y % 128 < 2 else bytes(colors[idx]))
    def chunk(name, body):
        return struct.pack(">I", len(body)) + name + body + struct.pack(">I", zlib.crc32(name + body))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(data, 6)) + chunk(b"IEND", b""))


def request(args, payload):
    req = urllib.request.Request(
        f"http://127.0.0.1:{args.port}/v1/chat/completions",
        json.dumps(payload).encode(),
        {"Content-Type": "application/json"},
    )
    start = time.monotonic()
    with urllib.request.urlopen(req, timeout=args.timeout) as response:
        result = json.load(response)
    return result, time.monotonic() - start


def sample_summary(samples):
    result = {}
    for pci in sorted({p for s in samples for p in s["gpus"]}):
        rows = [s["gpus"][pci] for s in samples if pci in s["gpus"]]
        result[pci] = {
            "vram_start_mib": rows[0]["used"] / MIB,
            "vram_peak_mib": max(r["used"] for r in rows) / MIB,
            "vram_end_mib": rows[-1]["used"] / MIB,
            "vram_min_free_mib": min(r["total"] - r["used"] for r in rows) / MIB,
            "gtt_peak_mib": max(r.get("gtt_used", 0) for r in rows) / MIB,
        }
    return result


def filtered_log(path, offset):
    with path.open("r", encoding="utf-8", errors="replace") as log:
        log.seek(offset)
        return [line.rstrip() for line in log if LOG_PATTERN.search(line)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", choices=("cpu", "dynamic"), required=True)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--model", default="llama-cpp")
    parser.add_argument("--server-log", required=True, type=Path,
                        help="tee output of the running server (essential for allocator and encoder timing)")
    parser.add_argument("--image", type=Path, action="append",
                        help="optional image(s); otherwise two synthetic images at 1024x768 and 1920x1080")
    parser.add_argument("--require-gpu", action="store_true",
                        help="stop with a handoff after the first image which falls back to CPU")
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--output", type=Path, default=ROOT / "bench-results")
    args = parser.parse_args()
    if not args.server_log.is_file():
        parser.error("--server-log must point to a readable server log")
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    folder = args.output / f"nemochonk-vision-{args.label}-{stamp}-{os.getpid()}"
    folder.mkdir(parents=True, exist_ok=False)
    images = []
    if args.image:
        for path in args.image:
            body = path.read_bytes()
            mime = mimetypes.guess_type(path.name)[0] or "image/png"
            images.append((path.name, body, mime, "Describe the main visible objects briefly."))
    else:
        for w, h in ((1024, 768), (1920, 1080)):
            images.append((f"grid-{w}x{h}.png", png(w, h), "image/png",
                           "Name the four quadrant colors in reading order. Answer briefly."))
    # Avoid archiving original user images or unrelated server log lines.
    write_json(folder / "run.json", {"label": args.label, "commit": git("rev-parse", "HEAD"),
                                    "model": args.model, "port": args.port,
                                    "images": [{"name": name, "sha256": hashlib.sha256(body).hexdigest(),
                                                "bytes": len(body)} for name, body, _, _ in images]})
    startup = [line for line in filtered_log(args.server_log, 0)
               if "vision estimate" in line or "compute buffer size" in line]
    (folder / "startup-buffer-estimates.log").write_text("\n".join(startup[-80:]) + "\n")
    summary = {}
    failure = None
    try:
        # A text-only sample before and after the images detects a broken restore or
        # material regression. Image requests use identical seeds and no prompt cache.
        tests = [("text-before", None), *[(f"image-{i+1}", image) for i, image in enumerate(images)],
                 ("text-after", None)]
        for label, image in tests:
            start_offset = args.server_log.stat().st_size
            if image:
                name, body, mime, prompt = image
                content = [{"type": "text", "text": prompt},
                           {"type": "image_url", "image_url": {"url": f"data:{mime};base64," +
                                                              base64.b64encode(body).decode()}}]
            else:
                content = "Write a concise 100-word explanation of why the sky appears blue."
            payload = {"model": args.model, "messages": [{"role": "user", "content": content}],
                       "temperature": 0.0, "seed": 42, "reasoning_effort": "low",
                       "max_tokens": 128, "cache_prompt": False, "stream": False}
            samples = [memory_sample()]
            stop = threading.Event()
            def poll():
                while not stop.wait(.15):
                    samples.append(memory_sample())
            thread = threading.Thread(target=poll, daemon=True)
            thread.start()
            say(f"{args.label}: {label}")
            try:
                result, wall = request(args, payload)
                write_json(folder / f"{label}-response.json", result)
            except urllib.error.HTTPError as exc:
                (folder / f"{label}-http-error.txt").write_bytes(exc.read())
                raise
            finally:
                stop.set()
                thread.join()
                samples.append(memory_sample())
                write_json(folder / f"{label}-memory.json", samples)
                # loggers may flush asynchronously
                time.sleep(.20)
                lines = filtered_log(args.server_log, start_offset)
                (folder / f"{label}-server.log").write_text("\n".join(lines) + "\n")
            encoded = [{"ms": float(ms), "status": int(status)}
                       for line in lines for ms, status in ENCODE_PATTERN.findall(line)]
            replans = {kind: {"count": int(count), "growth": int(growth), "reserve_ms": float(ms)}
                       for line in lines for kind, count, growth, ms in REPLAN_PATTERN.findall(line)}
            summary[label] = {"wall_s": wall, "timings": result.get("timings", {}),
                              "usage": result.get("usage", {}), "encode": encoded,
                              "replans_lifetime": replans,
                              "gpu_success": sum("GPU success" in line for line in lines),
                              "gpu_reuse": sum("completed streamed vision" in line and "borrowed=1" in line for line in lines),
                              "memory": sample_summary(samples)}
            write_json(folder / "summary.json", summary)
            say(f"{label}: wall={wall:.2f}s encoder={sum(row['ms'] for row in encoded)/1000:.2f}s "
                f"GPU successes={summary[label]['gpu_success']}, reused={summary[label]['gpu_reuse']}, replans={replans}")
            if image and args.require_gpu and not summary[label]["gpu_success"]:
                raise RuntimeError(f"{label}: no GPU success; skipping remaining tests")
    except (Exception, KeyboardInterrupt) as exc:
        failure = f"{type(exc).__name__}: {exc}"
        (folder / "error.txt").write_text(failure + "\n")
        say(failure)
    finally:
        archive = folder.with_name(folder.name + "-handoff.tar.gz")
        with tarfile.open(archive, "w:gz") as tar:
            tar.add(folder, arcname=folder.name)
        say(f"Handoff: {archive}")
    return 1 if failure else 0


if __name__ == "__main__":
    raise SystemExit(main())
