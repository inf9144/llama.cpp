#!/usr/bin/env python3
"""Compare a zero-draft completion diagnostic with the unmodified upstream parent."""
from __future__ import annotations

import argparse
import datetime as dt
from itertools import combinations
import json
import os
from pathlib import Path
import re
import subprocess

from build_pair import build_id
import completion_diagnose as diag
from gdn_ab import git
from prefill_diagnose import FUSION_FLAG, load_replay
from rocm_build import ROOT, SDK, build_lock, build_targets, rocm_env
UPSTREAM = "8b8de44c287ae2390adbb7a6d7e251f514602c43"
CASES = ('stock', 'baseline', 'candidate')
TIMEOUT_SECONDS = 180
runner = diag.runner


def build_stock(directory: Path, env: dict, jobs: int) -> Path:
    source = directory / 'source'
    build = directory / 'build'
    with build_lock(directory):
        if not source.exists():
            subprocess.run(['git', '-C', str(ROOT), 'worktree', 'add', '--detach', str(source), UPSTREAM], check=True)
        if (Path(git(source, 'rev-parse', '--show-toplevel')).resolve() != source or
                git(source, 'rev-parse', 'HEAD') != UPSTREAM or git(source, 'status', '--porcelain')):
            raise ValueError(f'Expected a clean {UPSTREAM[:8]} checkout in {source}')
        build_targets(source, build, env, jobs, False, ('llama-server',), extra=(
            '-DLLAMA_BUILD_TOOLS=ON', '-DLLAMA_BUILD_SERVER=ON', '-DLLAMA_BUILD_TESTS=OFF',
            '-DLLAMA_BUILD_UI=OFF', '-DLLAMA_USE_PREBUILT_UI=OFF',
        ))
    return build / 'bin/llama-server'


def load_inputs(source: Path) -> tuple[dict[str, Path], dict[str, str], Path, dict[str, dict], int]:
    previous = json.loads((source / 'report.json').read_text())
    position, fixed, _ = load_replay(source, previous)
    prompt = json.loads((source / 'prompt-tokens.json').read_text())
    greedy = diag.greedy_request(prompt, max(32, position + 1), fixed['seed'])
    binaries, builds, model_paths = {}, {}, {}
    for case in diag.CASES:
        expected = previous['binaries'][case]
        binary = Path(expected['binary'])
        if not binary.is_absolute() or diag.runtime_provenance(binary) != expected:
            raise ValueError(f'{case} runtime differs from the original replay')
        props = json.loads((source / case / 'replay/props.json').read_text())
        binaries[case], builds[case], model_paths[case] = binary, props['build_info'], Path(props['model_path'])
    model = model_paths['baseline']
    if model != model_paths['candidate'] or not model.is_absolute() or not model.is_file():
        raise ValueError('Expected the same existing local GGUF in both replay props.json files')
    return binaries, builds, model, {'greedy': greedy, 'prefix': fixed}, position


def launch_args(binary: Path, model: Path) -> list[str]:
    return [str(binary), '--model', str(model), '--no-mmproj', '--load-mode', 'mmap', '--lazy-mode', 'on',
            '--spec-type', 'none', '--moe-cache-mib', '0', '--cache-ram', '0', '--ctx-checkpoints', '0',
            '--device', 'ROCm0,ROCm1', '--gpu-layers', 'all', '--split-mode', 'layer', '--tensor-split', '60,40',
            '--override-tensor', runner.SHARED_HEAD_OVERRIDE, '--n-cpu-moe', '48', '--fit', 'off',
            '--ctx-size', '262144', '--flash-attn', 'on', '--cache-type-k', 'q8_0', '--cache-type-v', 'q8_0',
            '--parallel', '1', '--batch-size', '1024', '--ubatch-size', '1024', '--threads', '16', '--threads-batch', '16',
            '--host', runner.HOST, '--port', str(runner.PORT), '-lv', '4']


def prefill_batches(trace: Path, requests: dict[str, dict]) -> dict[str, list[int]]:
    log = trace.read_text(errors='replace')
    spans = re.split(r'new prompt, n_ctx_slot = \d+, n_keep = \d+, task\.n_tokens = (\d+)\b', log)
    sizes = [len(req['prompt']) for req in requests.values()]
    if list(map(int, spans[1::2])) != sizes:
        raise ValueError(f'Prompt sizes in {trace} do not match both requests')
    batches = {}
    for name, size, lines in zip(requests, sizes, spans[2::2]):
        starts = list(map(int, re.findall(r'cached n_tokens = (\d+), memory_seq_rm \[\d+, end\)', lines)))
        if not starts or starts[0] != 0 or starts != sorted(set(starts)) or starts[-1] >= size:
            raise ValueError(f'Missing or inconsistent {name} prefill boundaries in {trace}')
        batches[name] = [end - start for start, end in zip(starts, starts[1:] + [size])]
    return batches


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run', type=Path, required=True, help='Directory of the completed zero-draft diagnosis')
    parser.add_argument('--rocm', type=Path, default=SDK)
    parser.add_argument('--jobs', type=int, default=28)
    parser.add_argument('--build-dir', type=Path, default=Path('build-rocm-upstream-ab-20261204') / f'stock-{UPSTREAM[:8]}')
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error('--jobs must be positive')
    if runner.port_open():
        parser.error('Port 8080 is occupied')
    source = (ROOT / args.source_run.expanduser()).resolve()
    stamp = dt.datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    out = ROOT / 'results' / f'moe-stock-diagnose-{stamp}'
    out.mkdir(parents=True, exist_ok=False)
    report: dict = dict(complete=False, source_run=str(source), upstream=UPSTREAM, runs={}, comparisons={})
    try:
        binaries, builds, model, requests, position = load_inputs(source)
        env = {key: value for key, value in rocm_env(args.rocm).items() if not key.startswith('LLAMA_ARG_')}
        env[FUSION_FLAG] = '0'
        report.update(position=position, model=str(model), rocm=env['ROCM_PATH'], builds=builds,
                      prompt_sha256={name: diag.digest(req['prompt']) for name, req in requests.items()})
        binaries['stock'] = build_stock((ROOT / args.build_dir.expanduser()).resolve(), env, args.jobs)
        builds['stock'] = build_id(binaries['stock'], env)
        if not UPSTREAM.startswith(builds['stock'].split('-', 1)[1]):
            raise ValueError(f'Stock binary reports {builds["stock"]}, expected {UPSTREAM[:8]}')
        report['binaries'] = {case: diag.runtime_provenance(binary) for case, binary in binaries.items()}

        results, batches = {}, {}
        for case in CASES:
            binary = binaries[case]
            folder = out / case
            child_env = dict(env, LD_LIBRARY_PATH=os.pathsep.join((str(binary.parent), env.get('LD_LIBRARY_PATH', ''))))
            runner.say(f'{case} {builds[case]}: {requests["greedy"]["n_predict"]} greedy tokens and replay at {position}')
            results[case] = {}
            with diag.server(ROOT, folder, launch_args(binary, model), False, env=child_env,
                             note='Stock comparison, no draft model or MoE GPU cache', phase='mixed', timeout=TIMEOUT_SECONDS):
                props = json.loads((folder / 'props.json').read_text())
                runner.require_runtime_build(props, builds[case])
                if Path(props['model_path']) != model:
                    raise ValueError(f'{case} loaded a different model')
                for name, request in requests.items():
                    data = diag.http(folder, name, 'completion', request, timeout=TIMEOUT_SECONDS)
                    diag.validate_completion(data, request['prompt'], single=name == 'prefix', no_drafts=True)
                    results[case][name] = data
            batches[case] = prefill_batches(folder / 'instrumented/trace.log', requests)
            greedy, prefix = (results[case][name] for name in requests)
            top = prefix['completion_probabilities'][0]['top_logprobs'][:2]
            report['runs'][case] = dict(prefill_batches=batches[case], greedy_token_sha256=diag.digest(greedy['tokens']),
                                        greedy_tokens=len(greedy['tokens']), replay_top=top)
            runner.say(f'{case}: replay token {prefix["tokens"][0]}, prefill batches {batches[case]}')

        report['matching_prefill_batches'] = all(batches[case] == batches['stock'] for case in diag.CASES)
        if not report['matching_prefill_batches']:
            raise ValueError('Prefill batch boundaries differ between builds')
        for left, right in combinations(CASES, 2):
            comparison = {name: diag.compare(results[left][name], results[right][name]) for name in requests}
            report['comparisons'][f'{left}-{right}'] = comparison
            runner.say(f'{left} / {right}: greedy first difference={comparison["greedy"]["first_different_token"]}, '
                       f'replay max shared logprob delta={comparison["prefix"]["max_shared_logprob_delta"]}')
        report['complete'] = True
    except (Exception, KeyboardInterrupt) as exc:
        report['failure'] = f'{type(exc).__name__}: {exc}'
        runner.say('Diagnostic incomplete: ' + report['failure'])
    finally:
        runner.json_write(out / 'report.json', report)
        runner.say(f'Handoff: {runner.archive_suite(out)}')
    return int(not report['complete'])


if __name__ == '__main__':
    raise SystemExit(main())
