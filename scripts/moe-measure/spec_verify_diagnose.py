#!/usr/bin/env python3
"""Trace DFlash2 proposals and target sampling in a completed short A/B workload."""

import argparse
import datetime
import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess
import tempfile

import completion_diagnose as diag
from rocm_build import ROOT, rocm_env
from rollback_ab import encode, prepare_request

runner = diag.runner
CASES = ('baseline', 'candidate')


def trace_launcher(source, folder, library, trace):
    # upstream_ab puts the absolute binary and its temporary slot path on one line.
    invocation = re.compile(r'^(.+?) --slot-save-path .+? --no-context-shift ', re.M)
    match = invocation.search(source)
    if not match or len(shlex.split(match[1])) != 1:
        raise ValueError('Expected an upstream_ab launcher with a single llama-server binary')
    binary = Path(shlex.split(match[1])[0])
    if not binary.is_absolute() or not binary.is_file():
        raise ValueError(f'Original runtime is missing: {binary}')
    slots = folder / 'slots'
    slots.mkdir()
    prefix = f'env LD_PRELOAD={shlex.quote(str(library))} LLAMA_SPEC_VERIFY_TRACE={shlex.quote(str(trace))}'
    launch = folder / 'launch.fish'
    launch.write_text(source[:match.start()] + f'{prefix} {match[1]} '
                      f'--slot-save-path {shlex.quote(str(slots))} --no-context-shift ' + source[match.end():])
    return launch


def load_trace(path, drafted):
    events = iter(json.loads(line) for line in path.read_text().splitlines())
    anchor = next(events, None)
    if not anchor or anchor['event'] != 'anchor' or not anchor['p']:
        raise ValueError(f'Missing initial target distribution in {path}')
    rounds = []
    emitted = []
    can_rewind = False
    for draft in events:
        if draft['event'] == 'token':
            emitted.append(draft['token'])
            can_rewind = False
            continue
        if draft['event'] == 'rewind' and can_rewind:
            del emitted[-len(rounds[-1]['accepted']):]
            can_rewind = False
            continue
        if draft['event'] != 'draft' or len(draft['q']) != len(draft['tokens']) or not all(draft['q']):
            raise ValueError(f'Invalid draft distribution in {path}')
        samples = []
        for event in events:
            if event['event'] == 'accepted':
                break
            if event['event'] != 'target' or not event['p']:
                raise ValueError(f'Invalid target distribution in {path}')
            samples.append(event)
        else:
            raise ValueError(f'Incomplete verify round in {path}')
        if not samples or len(samples) != len(event['tokens']):
            raise ValueError(f'Target sampling trace did not cover the verify round in {path}')
        rounds.append(dict(prefix=emitted.copy(), draft=draft['tokens'], q=draft['q'], samples=samples, accepted=event['tokens']))
        emitted.extend(event['tokens'])
        can_rewind = True
    if not rounds or not emitted or emitted[0] != anchor['token'] or sum(len(r['draft']) for r in rounds) != drafted:
        raise ValueError(f'Trace did not cover all drafted tokens in {path}')
    return dict(anchor=anchor, rounds=rounds, tokens=emitted)


def distribution_delta(left, right):
    a, b = dict(left), dict(right)
    return max(abs(a.get(token, 0.0) - b.get(token, 0.0)) for token in a.keys() | b.keys())


def compare(left, right, count):
    a, b = left['anchor'], right['anchor']
    report = dict(first_different_token=diag.first_difference(left['tokens'][:count], right['tokens'][:count]),
                  anchor_tokens=[a['token'], b['token']], anchor_p_delta=distribution_delta(a['p'], b['p']),
                  shared_rounds=[])
    if a['token'] != b['token']:
        return report

    for index, (a, b) in enumerate(zip(left['rounds'], right['rounds']), 1):
        if a['prefix'] != b['prefix']:
            report['first_different_verify_prefix'] = dict(round=index, tokens=[a['prefix'], b['prefix']])
            break
        draft_diff = diag.first_difference(a['draft'], b['draft'])
        # Row i can be compared when the preceding proposed tokens match.
        row_limit = draft_diff + 1 if draft_diff is not None else len(a['draft']) + 1
        q_delta = [distribution_delta(x, y) for x, y in zip(a['q'][:row_limit], b['q'][:row_limit])]
        p_delta = [distribution_delta(x['p'], y['p'])
                   for x, y in zip(a['samples'][:row_limit], b['samples'][:row_limit])]
        row = dict(round=index, draft_tokens=[a['draft'], b['draft']], accepted_tokens=[a['accepted'], b['accepted']],
                   target_samples=[[s['token'] for s in r['samples'][:row_limit]] for r in (a, b)],
                   shared_prefix_draft_q_delta=q_delta, shared_prefix_target_p_delta=p_delta)
        report['shared_rounds'].append(row)
        if draft_diff is not None or a['accepted'] != b['accepted']:
            report['first_different_round'] = row
            break
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run', type=Path, required=True, help='Completed upstream_ab.py run with short results')
    parser.add_argument('--request', type=Path, default=Path('moe-first-request.json'))
    parser.add_argument('--freeze-draft-inputs', action='store_true',
                        help='Replay baseline target features in a second candidate run up to its first draft')
    args = parser.parse_args()
    if runner.port_open():
        parser.error('Port 8080 is occupied')
    source = (ROOT / args.source_run.expanduser()).resolve()
    out = ROOT / 'results' / f'moe-spec-verify-{datetime.datetime.now():%Y%m%d-%H%M%S-%f}'
    out.mkdir(parents=True)
    report = dict(complete=False, source_run=str(source), runs={})
    try:
        original = json.loads((source / 'report.json').read_text())
        if not original.get('complete') or not original.get('pairs', {}).get('short'):
            raise ValueError('Expected a complete short A/B run')
        control = original['pairs']['short'][0]
        request = encode(dict(prepare_request(ROOT / args.request, 1, 128), cache_prompt=False))
        if hashlib.sha256(request).hexdigest() != original['request_sha256']['short']:
            raise ValueError('Request differs from the original A/B workload')
        env = rocm_env(Path(original['sdk']))
        report['builds'] = original['builds']
        traces = {}
        variants = [(case, case) for case in CASES]
        sources = [Path(__file__).resolve().with_name('spec-verify-trace.cpp')]
        if args.freeze_draft_inputs:
            variants.append(('candidate_frozen', 'candidate'))
            sources.append(sources[0].with_name('spec-draft-features.cpp'))
            report['feature_chunks'] = {}
        with tempfile.TemporaryDirectory(prefix='spec-verify-trace-') as scratch:
            library = Path(scratch) / 'libspec-verify-trace.so'
            with (out / 'trace-build.log').open('wb') as log:
                subprocess.run(['c++', '-std=c++17', '-O2', '-shared', '-fPIC', '-I', str(ROOT / 'include'),
                                '-I', str(ROOT / 'ggml/include'), *map(str, sources), '-ldl', '-o', str(library)],
                               stdout=log, stderr=subprocess.STDOUT, check=True)
            for case, build_case in variants:
                folder = out / case
                folder.mkdir()
                frozen = case == 'candidate_frozen'
                child_env = dict(env)
                if args.freeze_draft_inputs:
                    key = 'LLAMA_SPEC_DRAFT_FEATURES_REPLAY' if frozen else 'LLAMA_SPEC_DRAFT_FEATURES_RECORD'
                    child_env[key] = str(Path(scratch) / ('baseline.features' if frozen else f'{case}.features'))
                trace = folder / 'verify.jsonl'
                launch = trace_launcher((source / f'launch-{build_case}.fish').read_text(), folder, library, trace)
                session = folder / 'server'
                runner.say(f'{case}: trace one original short request on {original["builds"][build_case]}')
                with diag.server(ROOT, session, launch, candidate=True, env=child_env, note='DFlash2 verify trace'):
                    props = json.loads((session / 'props.json').read_text())
                    runner.require_runtime_build(props, original['builds'][build_case])
                    trace.touch()
                    result = runner.send_request(request, session / 'workload', 180)
                if not frozen:
                    expected = control[build_case]['cold']
                    if any(result[key] != expected[key] for key in ('content_sha256', 'usage')) or any(
                            result['timings'][key] != expected['timings'][key] for key in ('draft_n', 'draft_n_accepted')):
                        raise ValueError(f'{case}: traced output or draft counters differ from the original run')
                if args.freeze_draft_inputs:
                    log = (session / 'instrumented/trace.log').read_text(errors='replace')
                    chunks = re.search(r'spec draft features: finished ([1-9]\d*) chunks before the first draft', log)
                    if not chunks:
                        raise ValueError(f'{case}: missing completed feature snapshot in the server log')
                    report['feature_chunks'][case] = int(chunks[1])
                traces[case] = load_trace(trace, result['timings']['draft_n'])
                if len(traces[case]['tokens']) < result['usage']['completion_tokens']:
                    raise ValueError(f'{case}: trace did not cover all generated tokens')
                report['runs'][case] = result
                status = 'baseline features replayed through the first draft' if frozen else 'original output reproduced'
                runner.say(f'{case}: {len(traces[case]["rounds"])} verify rounds, {status}')

        count = control['baseline']['cold']['usage']['completion_tokens']
        comparison = report['comparison'] = compare(traces['baseline'], traces['candidate'], count)
        runner.say(f'First different token: {comparison["first_different_token"]}, '
                   f'initial target max probability delta: {comparison["anchor_p_delta"]:.6g}')
        if row := comparison.get('first_different_round'):
            runner.say(f'First changed verify round {row["round"]}: '
                       f'draft {row["draft_tokens"][0]} / {row["draft_tokens"][1]}, '
                       f'accepted {row["accepted_tokens"][0]} / {row["accepted_tokens"][1]}')
            runner.say(f'Shared-prefix probability deltas: draft q={row["shared_prefix_draft_q_delta"]}, '
                       f'target p={row["shared_prefix_target_p_delta"]}')
        if args.freeze_draft_inputs:
            replay = report['frozen_comparison'] = compare(traces['baseline'], traces['candidate_frozen'], count)
            if not replay['shared_rounds'] or not comparison['shared_rounds']:
                raise ValueError('The first draft has no shared token prefix')
            native_q = comparison['shared_rounds'][0]['shared_prefix_draft_q_delta']
            frozen_q = replay['shared_rounds'][0]['shared_prefix_draft_q_delta']
            runner.say(f'First draft max probability deltas per row: native={native_q}, frozen features={frozen_q}')
        report['complete'] = True
    except (Exception, KeyboardInterrupt) as exc:
        report['failure'] = f'{type(exc).__name__}: {exc}'
        runner.say(f'Diagnostic incomplete: {report["failure"]}')
    finally:
        runner.json_write(out / 'report.json', report)
        runner.say(f'Handoff: {runner.archive_suite(out)}')
    return int(not report['complete'])


if __name__ == '__main__':
    raise SystemExit(main())
