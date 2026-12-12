#!/usr/bin/env python3
"""Compare target tensor samples using the existing zero-draft A/B runtimes."""
import argparse
from collections import Counter
import datetime as dt
import json
import math
from pathlib import Path
import re
import shlex
import struct
import subprocess
import tempfile

import prefill_diagnose as prefill

diag = prefill.diagnose
runner = diag.runner


def build_trace(root, directory, build, log):
    match = re.fullmatch(r'b\d+-([0-9a-f]{7,40})', build)
    if not match:
        raise ValueError(f'Unrecognized runtime build: {build}')
    revision = match[1]
    directory.mkdir()
    for header in ('ggml.h', 'ggml-alloc.h', 'ggml-backend.h'):
        content = subprocess.check_output(['git', '-C', str(root), 'show', f'{revision}:ggml/include/{header}'])
        (directory / header).write_bytes(content)
    library = directory / 'libtarget-tensor-trace.so'
    with log.open('wb') as stream:
        subprocess.run(['c++', '-std=c++17', '-O2', '-shared', '-fPIC', '-I', str(directory),
                        str(Path(__file__).resolve().with_name('target-tensor-trace.cpp')), '-ldl', '-o', str(library)],
                       stdout=stream, stderr=subprocess.STDOUT, check=True)
    return library


def read_trace(path):
    trace = {}
    seen = Counter()
    with path.open() as stream:
        for line in stream:
            fields = line.rstrip('\n').split('\t')
            if fields[0] == 'graph':
                graph, tokens = map(int, fields[1:])
                continue
            name, op, device, dtype, shape, *encoded = fields
            key = graph, tokens, name
            seen[key] += 1
            values = [struct.unpack('!f', bytes.fromhex(word))[0] for word in encoded]
            trace[(*key, seen[key])] = dict(op=op, device=device, dtype=dtype, shape=shape, values=values)
    if not trace:
        raise ValueError(f'No target tensors in {path}')
    return trace


def compare_tensors(left, right):
    comparisons = []
    for (graph, tokens, name, occurrence), a in left.items():
        b = right.get((graph, tokens, name, occurrence))
        if b is None or any(a[k] != b[k] for k in ('dtype', 'shape')):
            continue
        pairs = list(zip(a['values'], b['values'], strict=True))
        changed = sum(x != y for x, y in pairs)
        if not changed:
            continue
        finite = [(x, y) for x, y in pairs if math.isfinite(x) and math.isfinite(y)]
        delta = max((abs(x - y) for x, y in finite), default=0.0)
        magnitude = max((max(abs(x), abs(y)) for x, y in finite), default=0.0)
        comparisons.append(dict(graph=graph, graph_tokens=tokens, name=name, occurrence=occurrence, dtype=a['dtype'],
                                shape=a['shape'], baseline_op=a['op'], candidate_op=b['op'], baseline_device=a['device'],
                                candidate_device=b['device'], changed=changed, samples=len(pairs), max_abs_delta=delta,
                                relative_max=delta/magnitude if magnitude else 0.0,
                                nonfinite_changes=sum(x != y and not (math.isfinite(x) and math.isfinite(y)) for x, y in pairs)))
    return comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path.cwd())
    parser.add_argument('--source-run', type=Path, required=True, help='Completed zero-draft completion diagnostic')
    args = parser.parse_args()
    root = args.repo.resolve()
    source = (root / args.source_run).resolve()
    previous = json.loads((source / 'report.json').read_text())
    if not previous.get('complete') or previous.get('draft_max') != 0:
        parser.error('Expected a complete --draft-max 0 source run')
    try:
        launchers = prefill.load_launchers(root, source, previous)
        prompt = json.loads((source / 'prompt-tokens.json').read_text())
        if diag.digest(prompt) != previous['prompt_sha256']:
            raise ValueError('Prompt digest differs from the original run')
        original = json.loads((source / 'original-request.json').read_text())
        request = diag.greedy_request(prompt, 1, original['seed'])
        if runner.port_open():
            raise ValueError('Port 8080 is occupied')
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))

    stamp = dt.datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    out = root / 'results' / f'moe-target-tensors-{stamp}'
    out.mkdir(parents=True)
    report = dict(complete=False, source_run=str(source), prompt_tokens=len(prompt), responses={})
    try:
        traces = {}
        responses = {}
        with tempfile.TemporaryDirectory(prefix='target-tensor-trace-', dir=out) as scratch:
            for case, text in launchers.items():
                folder = out / case
                folder.mkdir()
                props = json.loads((source / case / 'greedy/props.json').read_text())
                library = build_trace(root, Path(scratch) / case, props['build_info'], folder / 'build.log')
                binary = shlex.quote(previous['binaries'][case]['binary'])
                trace_file, ready = folder / 'tensors.tsv', folder / 'ready'
                env = {'LLAMA_TARGET_TRACE_FILE': trace_file, 'LLAMA_TARGET_TRACE_READY': ready, 'LD_PRELOAD': library}
                prefix = 'env ' + ' '.join(f'{key}={shlex.quote(str(value))}' for key, value in env.items())
                launch = folder / 'launch.fish'
                invocation = binary + ' '
                if invocation not in text:
                    raise ValueError(f'Cannot locate the {case} binary in its launcher')
                launch.write_text(text.replace(invocation, prefix + ' ' + invocation, 1))
                runner.say(f'{case}: trace the original {len(prompt)}-token prefill with the MoE cache enabled')
                session = folder / 'server'
                with diag.server(root, session, launch, candidate=True, note='Target tensor samples with production placement'):
                    runner.require_runtime_build(json.loads((session / 'props.json').read_text()), props['build_info'])
                    ready.touch()
                    data = diag.http(session, 'first-token', 'completion', request, timeout=180)
                    diag.validate_completion(data, prompt, single=True, no_drafts=True)
                    responses[case] = data
                    comparison = diag.compare(previous['replay'][case]['0'], data)
                    comparison['matches_recorded_top_logprobs'] = (
                        comparison['tokens_equal'] and comparison['max_shared_logprob_delta'] == 0.0
                        and comparison['rows_with_top_id_changes'] == 0)
                    report['responses'][case] = comparison
                traces[case] = read_trace(trace_file)
                runner.say(f'{case}: captured {len(traces[case])} tensors, '
                           f'trace vs original logprob delta={report["responses"][case]["max_shared_logprob_delta"]}')

        report['comparison'] = diag.compare(responses['baseline'], responses['candidate'])
        report['tensor_differences'] = compare_tensors(traces['baseline'], traces['candidate'])
        report['captured'] = {case: len(trace) for case, trace in traces.items()}
        report['paired_tensors'] = len(traces['baseline'].keys() & traces['candidate'].keys())
        if not report['paired_tensors']:
            raise ValueError('No common tensors in the traces')
        report['complete'] = True
        for d in report['tensor_differences'][:8]:
            runner.say(f'graph {d["graph"]}: {d["name"]} {d["baseline_device"]}/{d["candidate_device"]}, '
                       f'changed {d["changed"]}/{d["samples"]}, max abs delta={d["max_abs_delta"]:.6g}')
    except (Exception, KeyboardInterrupt) as exc:
        report['failure'] = f'{type(exc).__name__}: {exc}'
        runner.say(f'Diagnostic incomplete: {report["failure"]}')
    finally:
        runner.json_write(out / 'report.json', report)
        runner.say(f'Handoff: {runner.archive_suite(out)}')
    return int(not report['complete'])


if __name__ == '__main__':
    raise SystemExit(main())
