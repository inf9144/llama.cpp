#!/usr/bin/env python3
"""Replay the first fixed-prefix mismatch from a zero-draft completion diagnostic.

Run the same one-token request with the original settings, with HIP backend
fusion disabled, and with the MoE GPU cache disabled. Use the same two runtimes.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
from pathlib import Path
import re

import completion_diagnose as diagnose

FUSION_FLAG = 'GGML_CUDA_DISABLE_FUSION'
MODES = ('default', 'fusion-off', 'moe-cache-off')


def load_replay(source: Path, previous: dict) -> tuple[int, dict, dict]:
    if not previous.get('complete') or previous.get('draft_max') != 0:
        raise ValueError('Expected a complete --draft-max 0 diagnostic')
    mismatches = [int(p) for p, comparison in previous['replay_comparisons'].items() if not comparison['tokens_equal']]
    if not mismatches:
        raise ValueError('The source run has no fixed-prefix token mismatch')
    position = min(mismatches)
    tokens = json.loads((source / 'prompt-tokens.json').read_text())
    if diagnose.digest(tokens) != previous['prompt_sha256']:
        raise ValueError('Source prompt digest does not match the previous report')
    seed = json.loads((source / 'original-request.json').read_text())['seed']
    prompt = tokens + previous['greedy']['baseline'][0]['tokens'][:position]
    request = diagnose.greedy_request(prompt, 1, seed)
    old_results = {}
    for case in diagnose.CASES:
        path = source / case / 'replay' / f'prefix-{position}-request.json'
        if json.loads(path.read_text()) != request:
            raise ValueError(f'Source request does not match the frozen prefix in {path}')
        old_results[case] = previous['replay'][case][str(position)]
        diagnose.validate_completion(old_results[case], prompt, single=True)
    return position, request, old_results


def load_launchers(root: Path, source: Path, previous: dict) -> dict[str, str]:
    template = (root / 'moe-server-reference.fish').read_text()
    if re.search(r'\b' + FUSION_FLAG + r'\b', template):
        raise ValueError(f'Remove the {FUSION_FLAG} override from the benchmark launcher')
    launchers = {}
    for case in diagnose.CASES:
        expected = previous['binaries'][case]
        binary = Path(expected['binary'])
        if not binary.is_absolute() or diagnose.runtime_provenance(binary) != expected:
            raise ValueError(f'{case} runtime differs from the original replay')
        text = diagnose.launch_text(template, binary, 0, previous['production_controls'],
                                    cache_mib=previous['cache_mib_override'])
        if text != (source / f'{case}.fish').read_text():
            raise ValueError(f'{case} launcher differs from the original replay')
        launchers[case] = text
    return launchers


def summarize(results: dict) -> dict:
    left, right = (results[case] for case in diagnose.CASES)
    return dict(diagnose.compare(left, right), baseline_token=left['tokens'][0], candidate_token=right['tokens'][0])


def run(root: Path, out: Path, source: Path, previous: dict, position: int, request: dict,
        old_results: dict, launchers: dict[str, str]) -> int:
    runner = diagnose.runner
    out.mkdir(parents=True, exist_ok=False)
    report: dict = dict(complete=False, source_run=str(source), position=position,
                        prompt_tokens=len(request['prompt']), prompt_sha256=diagnose.digest(request['prompt']),
                        binaries=previous['binaries'], original=summarize(old_results), modes={})
    default_results = {}
    try:
        for mode in MODES:
            cache_enabled = mode != 'moe-cache-off'
            env = dict(os.environ, **{FUSION_FLAG: str(int(mode == 'fusion-off'))})
            results = {}
            for case, text in launchers.items():
                launcher = out / f'{mode}-{case}.fish'
                if not cache_enabled:
                    text = diagnose.CACHE_BUDGET.sub('--moe-cache-mib 0,0', text)
                launcher.write_text(text)
                runner.say(f'{mode}/{case}: replay at {position}, {len(request["prompt"])} prompt tokens')
                with diagnose.server(root, out / mode / case, launcher, case == 'candidate' and cache_enabled,
                                     env=env, note=f'{mode} prefill replay; {FUSION_FLAG}={env[FUSION_FLAG]}'):
                    data = diagnose.http(out / mode / case, 'prefix', 'completion', request)
                    diagnose.validate_completion(data, request['prompt'], single=True)
                    results[case] = data
            comparison = summarize(results)
            if mode == 'default':
                default_results = results
            reference = old_results if mode == 'default' else default_results
            comparison['vs_reference'] = {case: diagnose.compare(reference[case], results[case]) for case in diagnose.CASES}
            report['modes'][mode] = comparison
            runner.say(f'{mode}: tokens {comparison["baseline_token"]}/{comparison["candidate_token"]}, '
                       f'max shared logprob delta={comparison["max_shared_logprob_delta"]}')
        report['complete'] = True
    except (Exception, KeyboardInterrupt) as exc:
        report['failure'] = f'{type(exc).__name__}: {exc}'
        runner.say('Diagnostic incomplete: ' + report['failure'])
    finally:
        runner.json_write(out / 'report.json', report)
        runner.say(f'Handoff: {runner.archive_suite(out)}')
    return int(not report['complete'])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path.cwd())
    parser.add_argument('--source-run', type=Path, required=True, help='Directory of the completed zero-draft diagnostic')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    root = args.repo.expanduser().resolve()
    source = (root / args.source_run.expanduser()).resolve()
    try:
        previous = json.loads((source / 'report.json').read_text())
        position, request, old_results = load_replay(source, previous)
        launchers = load_launchers(root, source, previous)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    if diagnose.runner.port_open():
        parser.error('Port 8080 is occupied')
    stamp = dt.datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    out = (root / (args.output or Path('results') / f'moe-prefill-diagnose-{stamp}')).resolve()
    return run(root, out, source, previous, position, request, old_results, launchers)


if __name__ == '__main__':
    raise SystemExit(main())
