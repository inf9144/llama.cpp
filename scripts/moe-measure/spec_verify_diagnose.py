#!/usr/bin/env python3
"""Trace DFlash2 proposals and target sampling in a completed short A/B workload."""

import argparse
from collections import Counter
import datetime
import hashlib
import json
import math
from pathlib import Path
import re
import shlex
import subprocess
import tempfile

import completion_diagnose as diag
from rocm_build import ROOT, rocm_env
from rollback_ab import encode, prepare_request
from target_tensor_diagnose import compare_tensors, read_trace

runner = diag.runner
CASES = ('baseline', 'candidate')
# Two FP32 epsilons at p=1 cover last-bit rounding and decimal serialization.
STAGE_PROBABILITY_TOLERANCE = 2 ** -22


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


def trace_request(folder, source, preload, env, build, request, label, *, startup_timeout=900, request_timeout=180):
    trace = folder / 'verify.jsonl'
    launch = trace_launcher(source, folder, preload, trace)
    session = folder / 'server'
    runner.say(f'{label}: trace one original short request on {build}')
    with diag.server(ROOT, session, launch, candidate=True, env=env, note='DFlash2 verify trace', timeout=startup_timeout):
        props = json.loads((session / 'props.json').read_text())
        runner.require_runtime_build(props, build)
        trace.touch()
        result = runner.send_request(request, session / 'workload', request_timeout)
    return result, trace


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


def build_trace(library, sources, log, build=None, extra_headers=()):
    includes = [ROOT / 'include', ROOT / 'ggml/include']
    if build:
        # A tensor's operation enum must match the runtime that owns the graph.
        revision = build.split('-', 1)[1]
        includes = [library.parent]
        library.parent.mkdir()
        headers = ('ggml.h', 'ggml-alloc.h', 'ggml-backend.h', 'ggml-cpu.h', 'ggml-opt.h', 'gguf.h')
        for header in ('include/llama.h', *(f'ggml/include/{name}' for name in headers), *extra_headers):
            data = subprocess.check_output(['git', 'show', f'{revision}:{header}'], cwd=ROOT, stderr=log)
            (library.parent / Path(header).name).write_bytes(data)
    subprocess.run(['c++', '-std=c++17', '-O2', '-shared', '-fPIC', *(f'-I{path}' for path in includes),
                    *map(str, sources), '-ldl', '-o', str(library)], stdout=log, stderr=subprocess.STDOUT, check=True)


def report_stages(out, source, prior, traces, report):
    tensors = {}
    controls = report['stage_controls'] = {}
    for case in traces:
        result = report['runs'][case]
        expected = prior['runs'][case]
        control = load_trace(source / case / 'verify.jsonl', expected['timings']['draft_n'])
        replay = compare(control, traces[case], result['usage']['completion_tokens'])
        first = next(iter(replay['shared_rounds']), None)
        same_tokens = bool(first and all(first[key][0] == first[key][1]
                                         for key in ('draft_tokens', 'accepted_tokens', 'target_samples')))
        delta = max([replay['anchor_p_delta'], *first['shared_prefix_draft_q_delta'],
                     *first['shared_prefix_target_p_delta']]) if first else None
        same_output = all(result[key] == expected[key] for key in ('content_sha256', 'usage'))
        same_counts = all(result['timings'][key] == expected['timings'][key] for key in ('draft_n', 'draft_n_accepted'))
        accepted = same_tokens and delta <= STAGE_PROBABILITY_TOLERANCE and same_output and same_counts
        controls[case] = dict(first_draft_matches=same_tokens and delta == 0.0,
                              max_probability_delta=delta, control_passed=accepted,
                              output_matches=same_output, draft_counters_match=same_counts, first_round=first)
        tensors[case] = read_trace(out / case / 'draft-stages.tsv')
        runner.say(f'{case}: {len(tensors[case])} stage tensors, first-round probability delta={delta}, '
                   f'completion matches={same_output}, draft counts match={same_counts}')

    left, right = tensors['baseline'], tensors['candidate_frozen']
    paired = [key for key in left.keys() & right.keys() if left[key]['shape'] == right[key]['shape']]
    for stage in ('inp_g_embeddings', 'inp_noise_embd', 'result_output'):
        if not any(key[2] == stage for key in paired):
            raise ValueError(f'The traces have no common {stage} tensor')
    differences = compare_tensors(left, right)
    report['stage_tensors'] = dict(paired=len(paired), differences=differences)
    if not all(c['control_passed'] for c in controls.values()):
        raise ValueError('Draft-stage control failed. See stage_controls before interpreting tensor differences')
    first_draft = max(key[0] for key in paired)
    for description, changes in (
            ('Injection', [d for d in differences if d['graph'] < first_draft]),
            ('First draft', [d for d in differences if d['graph'] == first_draft])):
        if not changes:
            runner.say(f'{description}: sampled stages agree')
            continue
        top = sorted(changes, key=lambda d: d['relative_max'], reverse=True)[:3]
        for change in [changes[0], *(d for d in top if d != changes[0])]:
            runner.say(f'{description}, graph {change["graph"]}: {change["name"]} '
                       f'{change["baseline_device"]}/{change["candidate_device"]}, '
                       f'{change["changed"]}/{change["samples"]} samples changed, '
                       f'max abs {change["max_abs_delta"]:.6g}, relative {change["relative_max"]:.3%}')


def compare_draft_row(left, right, round_number, position):
    if min(len(left['rounds']), len(right['rounds'])) < round_number:
        return dict(comparable=False, reason='The requested round was not reached')
    a, b = (trace['rounds'][round_number - 1] for trace in (left, right))
    if a['prefix'] != b['prefix'] or a['draft'][:position] != b['draft'][:position]:
        return dict(comparable=False, reason='Committed tokens or preceding draft tokens differ',
                    committed_lengths=[len(a['prefix']), len(b['prefix'])])
    if min(len(a['q']), len(b['q'])) <= position:
        return dict(comparable=False, reason='Draft ended before the requested position')
    qa, qb = a['q'][position], b['q'][position]
    ids = sorted({a['draft'][position], b['draft'][position]})
    p_delta = (distribution_delta(a['samples'][position]['p'], b['samples'][position]['p'])
               if min(len(a['samples']), len(b['samples'])) > position else None)
    return dict(comparable=True, committed_tokens=len(a['prefix']), draft_tokens=[a['draft'], b['draft']],
                accepted_tokens=[a['accepted'], b['accepted']], q_delta=distribution_delta(qa, qb), p_delta=p_delta,
                token_probabilities={token: [dict(q).get(token, 0.0) for q in (qa, qb)] for token in ids})


def report_first_divergence(out, source, prior, traces, report, round_number, position):
    originals = {case: load_trace(source / case / 'verify.jsonl', prior['runs'][case]['timings']['draft_n'])
                 for case in CASES}
    old_baseline = originals['baseline']
    baseline = traces['baseline']
    control = compare(old_baseline, baseline, len(old_baseline['tokens']))
    rows = control['shared_rounds'][:round_number]
    report['divergence_baseline_control'] = dict(anchor_p_delta=control['anchor_p_delta'], rounds=rows)
    if (control['anchor_p_delta'] > STAGE_PROBABILITY_TOLERANCE or len(rows) != round_number
            or any(row['draft_tokens'][0] != row['draft_tokens'][1]
            or row['accepted_tokens'][0] != row['accepted_tokens'][1]
            or row['target_samples'][0] != row['target_samples'][1]
            or max([0.0, *row['shared_prefix_draft_q_delta'],
                    *row['shared_prefix_target_p_delta']]) > STAGE_PROBABILITY_TOLERANCE for row in rows)):
        raise ValueError(f'The instrumented baseline changed through round {round_number}')
    reference = report['first_divergence_replays'] = {}
    replays = {'features': 'candidate_frozen', 'features_and_injected_kv': 'candidate_kv_frozen'}
    comparisons = {'native': originals['candidate'], **{name: traces[case] for name, case in replays.items()}}
    for name, trace in comparisons.items():
        result = reference[name] = compare_draft_row(baseline, trace, round_number, position)
        if result['comparable']:
            runner.say(f'Round {round_number}, draft position {position + 1}, {name}: '
                       f'proposed {result["draft_tokens"][0][position]} / {result["draft_tokens"][1][position]}, '
                       f'q delta={result["q_delta"]:.6g}, p delta={result["p_delta"]}, '
                       f'probabilities={result["token_probabilities"]}')
        else:
            runner.say(f'Round {round_number}, {name}: {result["reason"]}')

    left = read_trace(out / 'baseline' / 'draft-stages.tsv')
    last_graph = max(key[0] for key in left)
    for name, case in replays.items():
        right = read_trace(out / case / 'draft-stages.tsv')
        differences = compare_tensors(left, right)
        report.setdefault('stage_differences', {})[case] = differences
        if not reference[name]['comparable']:
            continue
        for change in [d for d in differences if d['graph'] == last_graph][:4]:
            runner.say(f'{case}, draft stage {change["name"]}: max abs delta={change["max_abs_delta"]:.6g}')


def compare_target_path(baseline, trace, expected, result, divergence):
    counts = ('draft_n', 'draft_n_accepted')
    count = expected['usage']['completion_tokens']
    first = diag.first_difference(baseline['tokens'][:count], trace['tokens'][:count])
    rounds = len(trace['rounds'])
    matches = (first is None and rounds == len(baseline['rounds'])
               and all(result[key] == expected[key] for key in ('content_sha256', 'usage'))
               and all(result['timings'][key] == expected['timings'][key] for key in counts))
    return dict(first_different_token=first, baseline_workload_matches=matches, verify_rounds=rounds,
                first_divergence=compare_draft_row(baseline, trace, divergence['round'], divergence['position']))


def emission_divergence(baseline, candidate, count):
    first = diag.first_difference(baseline['tokens'][:count], candidate['tokens'][:count])
    if first is None:
        raise ValueError('The reference traces emitted identical tokens')
    for index, (left, right) in enumerate(zip(baseline['rounds'], candidate['rounds']), 1):
        prefix = len(left['prefix'])
        if left['prefix'] != right['prefix']:
            break
        if prefix <= first < prefix + min(len(left['accepted']), len(right['accepted'])):
            row = compare_draft_row(baseline, candidate, index, first - prefix)
            if row['comparable'] and row['p_delta'] is not None:
                return dict(round=index, position=first - prefix, first_different_token=first)
            break
    raise ValueError('The first emitted difference has no shared verify round and draft prefix')


def require_same_request(expected, result, case):
    if (any(expected[key] != result[key] for key in ('content_sha256', 'usage'))
            or any(expected['timings'][key] != result['timings'][key] for key in ('draft_n', 'draft_n_accepted'))):
        raise ValueError(f'{case}: completion or draft counters differ from the reference request')


def replay_draft_cache(out, source, original, ple_source, request, env, report):
    # Reuse the PLE trace when its output also matches the new direct kernel's A/B.
    prior = json.loads((ple_source / 'report.json').read_text())
    baseline_source = Path(prior['divergence_source'])
    control = original['pairs']['short'][0]
    archived = {}
    for case, folder, trace_case in (('baseline', baseline_source, 'baseline'), ('candidate', ple_source, 'original-ple')):
        require_same_request(control[case]['cold'], prior['runs'][trace_case], f'archived {case}')
        archived[case] = load_trace(folder / trace_case / 'verify.jsonl', prior['runs'][trace_case]['timings']['draft_n'])

    expected = control['baseline']['cold']
    count = expected['usage']['completion_tokens']
    baseline, candidate = archived['baseline'], archived['candidate']
    divergence = report['divergence'] = emission_divergence(baseline, candidate, count)
    round_number, position = divergence['round'], divergence['position']
    comparisons = report['cache_replays'] = {
        'native': compare_target_path(baseline, candidate, expected, control['candidate']['cold'], divergence),
    }
    runner.say(f'Output token {divergence["first_different_token"] + 1}, verify round {round_number}, '
               f'draft position {position + 1}')
    sources = [Path(__file__).resolve().with_name(name) for name in ('spec-verify-trace.cpp', 'spec-draft-cache.cpp')]
    with tempfile.TemporaryDirectory(prefix='spec-draft-cache-') as scratch:
        scratch = Path(scratch)
        name = 'libspec-verify-trace.so'
        with (out / 'trace-build.log').open('wb') as log:
            for case in CASES:
                build_trace(scratch / case / name, sources, log, original['builds'][case])
        for label, case, mode in (('baseline', 'baseline', 'record'),
                                  ('candidate_self', 'candidate', 'self'),
                                  ('candidate_reference', 'candidate', 'reference')):
            folder = out / label
            folder.mkdir()
            child_env = dict(env, LLAMA_SPEC_DRAFT_CACHE_MODE=mode, LLAMA_SPEC_DRAFT_ROUNDS=str(round_number),
                             LLAMA_SPEC_DRAFT_CACHE_FILE=str(scratch / 'draft.cache'))
            launch = (source / f'launch-{case}.fish').read_text()
            result, path = trace_request(folder, launch, scratch / case / name, child_env, original['builds'][case],
                                         request, label)
            trace = load_trace(path, result['timings']['draft_n'])
            if len(trace['tokens']) < result['usage']['completion_tokens']:
                raise ValueError(f'{label}: trace did not cover all generated tokens')
            report['runs'][label] = result
            log = (folder / 'server/instrumented/trace.log').read_text(errors='replace')
            if f'spec draft cache: round={round_number} mode={mode} ' not in log:
                raise ValueError(f'{label}: draft cache snapshot was not applied')
            comparisons[label] = compare_target_path(baseline, trace, expected, result, divergence)
            if mode != 'reference':
                known = archived[case]
                check = compare_draft_row(known, trace, round_number, position)
                matches = (check['comparable'] and check['p_delta'] is not None
                           and max(check['q_delta'], check['p_delta']) <= STAGE_PROBABILITY_TOLERANCE
                           and check['draft_tokens'][0] == check['draft_tokens'][1]
                           and check['accepted_tokens'][0] == check['accepted_tokens'][1])
                comparisons[label]['snapshot_control'] = dict(matches=matches, **check)
                if mode == 'record' and (not matches or trace['tokens'][:count] != known['tokens'][:count]):
                    raise ValueError(f'{label}: cache snapshot control changed the verify trace')
                if mode == 'self':
                    runner.say(f'{label}: restore control matches={matches}, q delta={check.get("q_delta")}')
            row = comparisons[label]['first_divergence']
            if row['comparable']:
                runner.say(f'{label}: q delta={row["q_delta"]:.6g}, p delta={row["p_delta"]}, '
                           f'probabilities={row["token_probabilities"]}, accepted={row["accepted_tokens"]}')
            else:
                runner.say(f'{label}: {row["reason"]}')


def write_draft_history(path, trace, baseline, count):
    a, b = (data['rounds'][:count] for data in (trace, baseline))
    if len(a) < count or len(b) < count or any(
            (x['prefix'], x['accepted']) != (y['prefix'], y['accepted']) for x, y in zip(a, b)):
        raise ValueError('The original runs need a common committed history before the selected round')
    with path.open('w') as stream:
        print(count, file=stream)
        for row in a:
            print(len(row['prefix']), *row['prefix'], len(row['draft']), file=stream)
            for token, q in zip(row['draft'], row['q']):
                print(token, len(q), *(value for pair in q for value in pair), file=stream)


def replay_cache_features(out, source, original, cache_source, prior, request, env, report, history=None):
    if not prior.get('complete') or not prior.get('cache_replays') or prior['builds'] != original['builds']:
        raise ValueError('Expected a complete --replay-draft-cache run on the original builds')
    expected = prior['runs']['baseline']
    baseline = load_trace(cache_source / 'baseline/verify.jsonl', expected['timings']['draft_n'])
    control = original['pairs']['short'][0]
    divergence = report['divergence'] = prior['divergence']
    round_number = divergence['round']
    comparisons = report['feature_replays'] = {}
    sources = [Path(__file__).with_name(name) for name in ('spec-verify-trace.cpp', 'spec-draft-features.cpp')]
    report['cache_replay_comparisons'] = {name: prior['cache_replays'][name]
                                          for name in ('native', 'candidate_self', 'candidate_reference')}
    runner.say(f'Compare original features through verify round {round_number}, draft position {divergence["position"] + 1}')
    with tempfile.TemporaryDirectory(prefix='spec-cache-features-') as scratch:
        scratch = Path(scratch)
        name = 'libspec-verify-trace.so'
        history_rounds = round_number - 1 if history else 0
        if history_rounds:
            history_source, previous = history
            known = previous['runs']['candidate_control']
            require_same_request(control['candidate']['cold'], known, 'archived candidate control')
            native = load_trace(history_source / 'candidate_control/verify.jsonl', known['timings']['draft_n'])
            write_draft_history(scratch / 'draft-history.txt', native, baseline, history_rounds)
            runner.say(f'Replay candidate proposals and draft probabilities through round {history_rounds}')
        with (out / 'trace-build.log').open('wb') as log:
            for case in CASES:
                if history_rounds and case == 'candidate':
                    build_trace(scratch / case / name, [*sources, sources[0].with_name('spec-draft-history.cpp')],
                                log, original['builds'][case], ('common/speculative.h', 'common/common.h', 'include/llama-cpp.h'))
                else:
                    build_trace(scratch / case / name, sources, log, original['builds'][case])
        for label, case, mode, tape in (
                ('baseline', 'baseline', 'RECORD', 'baseline.features'),
                ('candidate_control', 'candidate', 'RECORD', 'candidate.features'),
                ('candidate_features', 'candidate', 'REPLAY', 'baseline.features')):
            folder = out / label
            folder.mkdir()
            child_env = dict(env, LLAMA_SPEC_DRAFT_MATCH_PREFIX='1', LLAMA_SPEC_DRAFT_ROUNDS=str(round_number))
            child_env[f'LLAMA_SPEC_DRAFT_FEATURES_{mode}'] = str(scratch / tape)
            if history_rounds and case == 'candidate':
                child_env['LLAMA_SPEC_DRAFT_HISTORY'] = str(scratch / 'draft-history.txt')
            launch = (source / f'launch-{case}.fish').read_text()
            result, path = trace_request(folder, launch, scratch / case / name, child_env, original['builds'][case],
                                         request, label)
            trace = load_trace(path, result['timings']['draft_n'])
            count = result['usage']['completion_tokens']
            if len(trace['tokens']) < count:
                raise ValueError(f'{label}: trace did not cover all generated tokens')
            report['runs'][label] = result
            log = (folder / 'server/instrumented/trace.log').read_text(errors='replace')
            status = re.search(r'spec draft features: (finished|stopped) (?:after )?(\d+) chunks before '
                               r'(?:draft round (\d+)|the first draft)', log)
            if not status:
                raise ValueError(f'{label}: missing feature capture or replay status in the server log')
            compared = comparisons[label] = compare_target_path(baseline, trace, expected, result, divergence)
            finished = status[1] == 'finished'
            compared['feature_tape'] = dict(finished=finished, chunks=int(status[2]), round=int(status[3] or 1))
            if history_rounds and case == 'candidate':
                rows = trace['rounds'][:history_rounds]
                same_history = len(rows) == history_rounds and all(
                    all(a[key] == b[key] for key in ('prefix', 'draft', 'q', 'accepted'))
                    for a, b in zip(rows, native['rounds']))
                compared['history_matches'] = same_history
                if not same_history or f'spec draft history: replayed {history_rounds} rounds\n' not in log:
                    raise ValueError(f'{label}: replay did not reproduce the original candidate verify history')
                if mode == 'RECORD':
                    row = compare_draft_row(native, trace, round_number, divergence['position'])
                    if (not row['comparable'] or row['p_delta'] is None
                            or max(row['q_delta'], row['p_delta']) > STAGE_PROBABILITY_TOLERANCE
                            or row['draft_tokens'][0] != row['draft_tokens'][1]
                            or row['accepted_tokens'][0] != row['accepted_tokens'][1]):
                        raise ValueError(f'{label}: the pinned history changed the control at round {round_number}')
            if mode == 'RECORD':
                require_same_request(control[case]['cold'], result, label)
                if not finished:
                    raise ValueError(f'{label}: feature capture stopped before the selected round')
            if label == 'baseline':
                row = compared['first_divergence']
                if (not compared['baseline_workload_matches'] or not row['comparable'] or row['p_delta'] is None
                        or max(row['q_delta'], row['p_delta']) > STAGE_PROBABILITY_TOLERANCE
                        or row['draft_tokens'][0] != row['draft_tokens'][1]
                        or row['accepted_tokens'][0] != row['accepted_tokens'][1]):
                    raise ValueError(f'{label}: feature capture changed the reference verify decision')
                continue

            if mode == 'REPLAY' and not finished:
                runner.say(f'{label}: feature replay stopped before round {compared["feature_tape"]["round"]} '
                           f'after {status[2]} matching chunks')
            row = compared['first_divergence']
            if row['comparable'] and finished:
                runner.say(f'{label}: round {round_number} q delta={row["q_delta"]:.6g}, p delta={row["p_delta"]}, '
                           f'probabilities={row["token_probabilities"]}, accepted={row["accepted_tokens"]}')
            elif finished:
                runner.say(f'{label}: round {round_number} cannot be compared: {row["reason"]}')
                first_row = compare_draft_row(baseline, trace, round_number, 0)
                if first_row['comparable']:
                    compared['first_draft_position'] = first_row
                    proposals = [tokens[0] for tokens in first_row['draft_tokens']]
                    runner.say(f'{label}: draft position 1 q delta={first_row["q_delta"]:.6g}, '
                               f'proposals={proposals}')
            first = compared['first_different_token']
            timings = result['timings']
            runner.say(f'{label}: first different output token={first + 1 if first is not None else "none"}, '
                       f'{compared["verify_rounds"]} verify rounds, {timings["draft_n_accepted"]}/{timings["draft_n"]} drafts accepted')
            if history_rounds and not finished:
                raise ValueError(f'{label}: the feature replay ended before the selected round')


def measure_feature_error(log, layers, chunks):
    rows = re.findall(r'^spec target features: (\d+) (\d+) (\d+) (\S+) (\S+) (\S+)$', log, re.M)
    if [int(row[0]) for row in rows] != list(range(len(layers))) * chunks:
        raise ValueError('The feature comparison did not cover all layers and prompt chunks')
    result = {}
    for index, layer in enumerate(layers):
        samples = rows[index::len(layers)]
        error = sum(float(sample[3]) for sample in samples)
        norm = sum(float(sample[4]) for sample in samples)
        result[layer] = dict(rows=sum(int(s[1]) for s in samples), changed=sum(int(s[2]) for s in samples),
                             relative_l2=math.sqrt(error / norm) if norm else None,
                             max_abs=max(float(s[5]) for s in samples))
    return result


def probe_target_fusions(out, source, original, prior, request, env, report):
    if (not prior.get('complete') or not prior.get('feature_replays', {}).get('candidate_features', {}).get('history_matches')
            or prior['builds'] != original['builds']):
        raise ValueError('Expected a complete --replay-cache-with-fixed-history run on the original builds')
    cases = [(label, source, original) for label in ('baseline', 'native', 'gdn-conv', 'hc-post', 'hc-norm-placement')]
    probe_prompt_features(out, cases, prior, request, env, report)


def probe_target_rounding(out, source, original, prior, run_paths, request, env, report):
    if not prior.get('complete') or not prior.get('target_fusions', {}).get('native') or prior['builds'] != original['builds']:
        raise ValueError('Expected a complete --probe-target-fusions run on the original builds')
    cases = [('baseline', source, original)]
    variants = (('upstream-fp32', '9550c2c91f19fe681d0df9ed3301f0b4f22d8f08'),
                ('baseline-order-fp32', 'bc60d0a5d3e684a964e05885883e8b3e5f81a55d'))
    sources = report['rounding_sources'] = {}
    for (label, revision), path in zip(variants, run_paths, strict=True):
        run = json.loads((path / 'report.json').read_text())
        if (not run.get('complete') or not run.get('pairs', {}).get('short') or
                any(run[key] != original[key] for key in ('cache_mib', 'sdk')) or
                run['request_sha256']['short'] != original['request_sha256']['short'] or
                run['revisions'] != dict(baseline=original['revisions']['baseline'], candidate=revision)):
            raise ValueError(f'{path}: expected the short A/B for {revision[:9]} with the original workload')
        sources[label] = str(path)
        cases.append((label, path, run))
    probe_prompt_features(out, cases, prior, request, env, report, rounding=True)


def probe_prompt_features(out, cases, prior, request, env, report, *, rounding=False):
    divergence = report['divergence'] = prior['divergence']
    comparisons = report['target_rounding' if rounding else 'target_fusions'] = {}
    builds = report['variant_builds'] = {}
    sources = [Path(__file__).with_name(name) for name in ('spec-verify-trace.cpp', 'spec-draft-features.cpp')]
    with tempfile.TemporaryDirectory(prefix='spec-prompt-features-') as scratch:
        scratch = Path(scratch)
        preloads = {}
        with (out / 'trace-build.log').open('wb') as log:
            for label, _, run in cases:
                case = 'baseline' if label == 'baseline' else 'candidate'
                build = builds[label] = run['builds'][case]
                if build in preloads:
                    continue
                library = scratch / build / 'libspec-verify-trace.so'
                files = sources
                if case == 'candidate' and not rounding:
                    files = [*files, sources[0].with_name('spec-target-fusions.cpp')]
                build_trace(library, files, log, build)
                preloads[build] = str(library)
                if case == 'candidate' and rounding:
                    ple = scratch / f'{build}-ple' / 'libspec-legacy-ple.so'
                    build_trace(ple, [sources[0].with_name('spec-target-paths.cpp')], log, build)
                    preloads[build] += f':{ple}'
        tape = str(scratch / 'baseline.features')
        for label, source, original in cases:
            case = 'baseline' if label == 'baseline' else 'candidate'
            folder = out / label
            folder.mkdir()
            child_env = dict(env, LLAMA_SPEC_DRAFT_ROUNDS='1')
            if case == 'baseline':
                child_env['LLAMA_SPEC_DRAFT_FEATURES_RECORD'] = tape
            else:
                child_env.update(LLAMA_SPEC_DRAFT_FEATURES_REPLAY=tape, LLAMA_SPEC_DRAFT_COMPARE_LAYERS=str(len(layers)))
                if rounding:
                    child_env['LLAMA_SPEC_LEGACY_PLE'] = '1'
                elif label != 'native':
                    child_env['LLAMA_SPEC_TARGET_FUSION'] = label
            build = builds[label]
            result, path = trace_request(folder, (source / f'launch-{case}.fish').read_text(), preloads[build],
                                         child_env, build, request, label)
            report['runs'][label] = result
            trace = load_trace(path, result['timings']['draft_n'])
            if len(trace['tokens']) < result['usage']['completion_tokens']:
                raise ValueError(f'{label}: trace did not cover all generated tokens')
            log = (folder / 'server/instrumented/trace.log').read_text(errors='replace')
            marker = re.search(r'spec draft features: finished ([1-9]\d*) chunks before the first draft', log)
            if not marker:
                raise ValueError(f'{label}: missing completed prompt feature capture in the server log')
            if label in ('baseline', 'native'):
                require_same_request(original['pairs']['short'][0][case]['cold'], result, label)
            if case == 'baseline':
                expected, baseline, chunks = result, trace, int(marker[1])
                match = re.search(r'DFlash extract_layers = (\[[\d, ]+\])', log)
                if not match:
                    raise ValueError('Missing the DFlash target layers in the baseline log')
                layers = report['target_layers'] = json.loads(match[1])
                runner.say(f'Compare {chunks} prompt feature chunks from target layers {layers}')
                continue
            if int(marker[1]) != chunks:
                raise ValueError(f'{label}: prompt chunk count differs from the baseline')
            entry = comparisons[label] = compare_target_path(baseline, trace, expected, result, divergence)
            entry['prompt_features'] = measure_feature_error(log, layers, chunks)
            if rounding:
                paths = re.findall(r'spec target paths: qsa_rows=\d+ ple_direct=(\d+) ple_original=(\d+)', log)
                entry['original_ple_nodes'] = sum(int(row[1]) for row in paths)
                if not entry['original_ple_nodes'] or any(int(row[0]) for row in paths):
                    raise ValueError(f'{label}: the original PLE graph was not used exclusively')
                details = f'original PLE nodes={entry["original_ple_nodes"]}'
                if label == 'upstream-fp32':
                    native = prior['runs']['native']
                    entry['matches_direct_ple_completion'] = result['content_sha256'] == native['content_sha256']
                    entry['matches_direct_ple_features'] = (
                        {str(k): v for k, v in entry['prompt_features'].items()} ==
                        prior['target_fusions']['native']['prompt_features'])
                    runner.say(f'{label}: original PLE vs corrected direct PLE: '
                               f'completion matches={entry["matches_direct_ple_completion"]}, '
                               f'feature metrics match={entry["matches_direct_ple_features"]}')
            else:
                entry['bypassed'] = log.count(f'spec target fusions: bypassed {label}\n')
                details = f'bypassed {entry["bypassed"]}'
            errors = ', '.join(f'{layer}={value["relative_l2"]:.3%}' for layer, value in entry['prompt_features'].items()
                               if value["relative_l2"] is not None)
            row = entry['first_divergence']
            q = f'{row["q_delta"]:.6g}' if row['comparable'] else row['reason']
            first = entry['first_different_token']
            t = result['timings']
            runner.say(f'{label}: {details}; prompt feature error {errors}; '
                       f'round {divergence["round"]} q delta={q}; first different output token={first + 1 if first is not None else "none"}; '
                       f'{t["draft_n_accepted"]}/{t["draft_n"]} drafts accepted')


def trace_target_paths(out, source, original, source_trace, replay, request, env, report):
    if not replay.get('complete') or not replay.get('first_divergence_replays') or replay['builds'] != original['builds']:
        raise ValueError('Expected a complete --trace-first-divergence run on the original builds')
    native_source = Path(replay['stage_source'])
    previous = json.loads((native_source / 'report.json').read_text())
    if not previous.get('complete') or previous['builds'] != original['builds']:
        raise ValueError('Expected the original native candidate trace')
    report['divergence'] = replay['divergence']
    expected = replay['runs']['baseline']
    baseline = load_trace(source_trace / 'baseline/verify.jsonl', expected['timings']['draft_n'])
    candidate = previous['runs']['candidate']
    native = load_trace(native_source / 'candidate/verify.jsonl', candidate['timings']['draft_n'])
    report['runs'].update(baseline=expected, native=candidate)
    comparisons = report['target_path_comparisons'] = {
        'native': compare_target_path(baseline, native, expected, candidate, replay['divergence']),
    }

    flags = ('LLAMA_KV_ROWS_DISABLE', 'LLAMA_SPEC_LEGACY_PLE')
    launch = (source / 'launch-candidate.fish').read_text()
    build = original['builds']['candidate']
    sources = [Path(__file__).with_name(name) for name in ('spec-verify-trace.cpp', 'spec-target-paths.cpp')]
    with tempfile.TemporaryDirectory(prefix='spec-target-paths-') as scratch:
        library = Path(scratch) / 'candidate' / 'libspec-verify-trace.so'
        with (out / 'trace-build.log').open('wb') as log:
            build_trace(library, sources, log, build)
        for case, enabled in (('qsa-mask', flags[:1]), ('original-ple', flags[1:]), ('qsa-mask-original-ple', flags)):
            folder = out / case
            folder.mkdir()
            child_env = {key: value for key, value in env.items() if key not in flags}
            child_env.update(dict.fromkeys(enabled, '1'))
            result, trace_path = trace_request(folder, launch, library, child_env, build, request, case)
            trace = load_trace(trace_path, result['timings']['draft_n'])
            if len(trace['tokens']) < result['usage']['completion_tokens']:
                raise ValueError(f'{case}: trace did not cover all generated tokens')
            report['runs'][case] = result
            comparison = comparisons[case] = compare_target_path(baseline, trace, expected, result, replay['divergence'])
            log = (folder / 'server/instrumented/trace.log').read_text(errors='replace')
            paths = [tuple(map(int, row)) for row in re.findall(
                r'spec target paths: qsa_rows=(\d+) ple_direct=(\d+) ple_original=(\d+)', log)]
            actual = comparison['graph_nodes'] = dict(zip(('qsa_rows', 'ple_direct', 'ple_original'), map(sum, zip(*paths))))
            legacy_ple = flags[1] in enabled
            if (not paths or (flags[0] in enabled and actual['qsa_rows']) or
                    bool(actual['ple_direct']) == legacy_ple or bool(actual['ple_original']) != legacy_ple):
                raise ValueError(f'{case}: unexpected target paths {actual}')
            row = comparison['first_divergence']
            q = f'{row["q_delta"]:.6g}' if row['comparable'] else row['reason']
            t = result['timings']
            runner.say(f'{case}: first different token={comparison["first_different_token"]}, '
                       f'round {replay["divergence"]["round"]} q delta={q}, '
                       f'{t["draft_n_accepted"]}/{t["draft_n"]} drafts accepted, '
                       f'{comparison["verify_rounds"]} verify rounds, '
                       f'baseline workload matches={comparison["baseline_workload_matches"]}')


def read_prefill_splits(path):
    log = path.read_text()
    batch = re.search(r'^batch\t([1-9]\d*)$', log, re.M)
    scheduled = re.search(r'^scheduled\t([1-9]\d*)$', log, re.M)
    rows = re.findall(r'^split\t(\d+)\t([^\t\n]+)\t(\d+)$', log, re.M)
    if not batch or not scheduled or [int(i) for i, _, _ in rows] != list(range(int(scheduled[1]))):
        raise ValueError(f'Backend submissions do not match the scheduler splits in {path}')
    return dict(batch=int(batch[1]), total=len(rows), backends=dict(Counter(name for _, name, _ in rows)))


def probe_first_target_layer(out, source, original, prior, request, env, report):
    if prior is not None and (not prior.get('complete') or not prior.get('target_rounding') or
                              prior['builds'] != original['builds']):
        raise ValueError('Expected a complete --probe-target-rounding run on the original builds')
    expected = original['pairs']['short'][0]
    sources = [Path(__file__).with_name(name) for name in ('spec-verify-trace.cpp', 'spec-first-target-layer.cpp')]
    controls = report['first_layer_controls'] = {}
    stages = report['first_layer'] = {}
    inputs = {'q', 'k', 'v', 'gate', 'beta', 'state', 'projection-input'}
    outputs = {'gdn-output', 'projection-output'}
    captures = [('baseline', 'baseline', 'record'), ('candidate-control', 'candidate', 'compare')]
    verify = {}
    if prior is not None:
        captures.append(('candidate-replay', 'candidate', 'replay'))
    else:
        plans = report['prefill_splits'] = {}
    with tempfile.TemporaryDirectory(prefix='spec-first-layer-') as scratch:
        scratch = Path(scratch)
        name = 'libspec-first-layer.so'
        with (out / 'trace-build.log').open('wb') as log:
            for case in CASES:
                build_trace(scratch / case / name, sources, log, original['builds'][case])
        tape = scratch / 'tensors'
        tape.mkdir()
        for label, case, mode in captures:
            folder = out / label
            folder.mkdir()
            child_env = dict(env, LLAMA_SPEC_FIRST_LAYER_MODE=mode, LLAMA_SPEC_FIRST_LAYER_TAPE=str(tape))
            if prior is None:
                placement = folder / 'prefill-splits.tsv'
                child_env['LLAMA_SPEC_PREFILL_PLACEMENT'] = str(placement)
            launch = (source / f'launch-{case}.fish').read_text()
            result, path = trace_request(folder, launch, scratch / case / name, child_env, original['builds'][case], request, label)
            report['runs'][label] = result
            log = (folder / 'server/instrumented/trace.log').read_text(errors='replace')
            layout = re.search(r'^spec first layer: prompt batch=(\d+) weight=(\S+) type=(\S+)$', log, re.M)
            if not layout or 'spec first layer: completed first prompt batch\n' not in log:
                raise ValueError(f'{label}: first recurrent prefill layer was not captured')
            if mode != 'replay':
                try:
                    require_same_request(expected[case]['cold'], result, label)
                except ValueError as exc:
                    controls[label] = False
                    runner.say(f'{exc}; interpret tensor comparisons within the instrumented graph')
                else:
                    controls[label] = True
            if prior is None:
                plan = plans[label] = read_prefill_splits(placement)
                verify[label] = load_trace(path, result['timings']['draft_n'])
                runner.say(f'{label}: {plan["total"]} splits for {plan["batch"]} tokens {plan["backends"]}; '
                           f'{len(verify[label]["rounds"])} verify rounds')
            if mode == 'record':
                baseline_layout = layout.groups()
                continue
            if layout.groups() != baseline_layout:
                raise ValueError(f'{label}: the prompt batch or the output projection differs from the baseline')
            observed = stages[label] = {}
            for tag, count, changed, error, norm, peak, replayed in re.findall(
                    r'^spec first layer tensor: (\S+) (\d+) (\d+) (\S+) (\S+) (\S+) ([01])$', log, re.M):
                norm, error = float(norm), float(error)
                observed[tag] = dict(elements=int(count), changed=int(changed), max_abs=float(peak),
                                     relative_l2=math.sqrt(error / norm) if norm else None, restored=replayed == '1')
            restored = {tag for tag, item in observed.items() if item['restored']}
            if observed.keys() != inputs | outputs or restored != (inputs if mode == 'replay' else set()):
                raise ValueError(f'{label}: the observed first-layer stages or restored operands were incomplete')
            tags = ('q', 'k', 'gdn-output', 'projection-input', 'projection-output') if prior is None else (
                'gdn-output', 'projection-output')
            for tag in tags:
                data = observed[tag]
                runner.say(f'{label}/{tag}: {data["changed"]}/{data["elements"]} values differ, '
                           f'max abs {data["max_abs"]:.8g}')
    if prior is None:
        count = expected['baseline']['cold']['usage']['completion_tokens']
        report['comparison'] = compare(verify['baseline'], verify['candidate-control'], count)
        first = report['comparison']['first_different_token']
        runner.say(f'First different output token: {first + 1 if first is not None else "none"}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source_arg = parser.add_mutually_exclusive_group(required=True)
    source_arg.add_argument('--source-run', type=Path, help='Completed upstream_ab.py run with short results')
    source_arg.add_argument('--trace-draft-stages', type=Path, metavar='VERIFY_RUN',
                            help='Trace tensors for baseline and frozen candidate from a completed feature replay')
    source_arg.add_argument('--trace-first-divergence', type=Path, metavar='VERIFY_RUN',
                            help='Replay baseline features and injected K/V through the first different proposal')
    source_arg.add_argument('--trace-target-paths', type=Path, metavar='DIVERGENCE_RUN',
                            help='Compare the QSA mask and original PLE convolution using the existing candidate')
    source_arg.add_argument('--replay-cache-features', type=Path, metavar='CACHE_REPLAY_RUN',
                            help='Rebuild the candidate draft cache with baseline target features through the same verify round')
    source_arg.add_argument('--replay-cache-with-fixed-history', type=Path, metavar='FEATURE_REPLAY_RUN',
                            help='Repeat the feature replay with the earlier candidate proposals and probabilities held fixed')
    source_arg.add_argument('--probe-target-fusions', type=Path, metavar='FIXED_HISTORY_RUN',
                            help='Compare prompt features while bypassing individual target fusion and placement changes')
    source_arg.add_argument('--probe-target-rounding', type=Path, nargs=3,
                            metavar=('FUSION_RUN', 'UPSTREAM_FP32_AB', 'BASELINE_ORDER_AB'),
                            help='Compare the existing gfx11 FP32 reduction builds with the same original PLE graph')
    source_arg.add_argument('--probe-first-target-layer', type=Path, metavar='SHORT_AB_OR_ROUNDING_RUN',
                            help='Compare GDN and prefill splits from a short A/B, or replay a rounding diagnostic')
    parser.add_argument('--request', type=Path, default=Path('moe-first-request.json'))
    parser.add_argument('--freeze-draft-inputs', action='store_true',
                        help='Replay baseline target features in a second candidate run up to its first draft')
    parser.add_argument('--replay-draft-cache', type=Path, metavar='TARGET_PATHS_RUN',
                        help='With --source-run, replace the draft KV state at the first differing emitted token')
    args = parser.parse_args()
    if args.replay_draft_cache and (not args.source_run or args.freeze_draft_inputs):
        parser.error('--replay-draft-cache requires --source-run and a native short A/B request')
    if runner.port_open():
        parser.error('Port 8080 is occupied')
    out = ROOT / 'results' / f'moe-spec-verify-{datetime.datetime.now():%Y%m%d-%H%M%S-%f}'
    out.mkdir(parents=True)
    report = dict(complete=False, runs={})
    try:
        stage_source = None
        history = None
        stage_option = args.trace_draft_stages or args.trace_first_divergence
        freeze_inputs = args.freeze_draft_inputs or stage_option is not None
        rounds = 1
        if stage_option:
            stage_source = (ROOT / stage_option.expanduser()).resolve()
            prior = json.loads((stage_source / 'report.json').read_text())
            if not prior.get('complete') or not prior.get('frozen_comparison'):
                raise ValueError('Expected a complete --freeze-draft-inputs trace')
            source = Path(prior['source_run'])
            report['stage_source'] = str(stage_source)
            if args.trace_first_divergence:
                first = prior.get('comparison', {}).get('first_different_round')
                if not first or (position := diag.first_difference(*first['draft_tokens'])) is None or any(
                        len(tokens) <= position for tokens in first['draft_tokens']):
                    raise ValueError('The source trace must have a first differing draft proposal within a shared round')
                rounds = first['round']
                report['divergence'] = dict(round=rounds, position=position)
        elif args.trace_target_paths:
            source_trace = (ROOT / args.trace_target_paths.expanduser()).resolve()
            replay = json.loads((source_trace / 'report.json').read_text())
            source = Path(replay['source_run'])
            report['divergence_source'] = str(source_trace)
        elif args.probe_target_fusions or args.probe_target_rounding or args.probe_first_target_layer:
            target_run = args.probe_target_fusions or args.probe_first_target_layer or args.probe_target_rounding[0]
            target_source = (ROOT / target_run.expanduser()).resolve()
            prior = json.loads((target_source / 'report.json').read_text())
            if args.probe_first_target_layer and prior.get('pairs', {}).get('short'):
                source, prior = target_source, None
            else:
                source = Path(prior['source_run'])
            report['target_probe_source'] = str(target_source)
        elif args.replay_cache_features or args.replay_cache_with_fixed_history:
            if args.replay_cache_with_fixed_history:
                history_source = (ROOT / args.replay_cache_with_fixed_history.expanduser()).resolve()
                previous = json.loads((history_source / 'report.json').read_text())
                if not previous.get('complete') or not previous.get('feature_replays', {}).get('candidate_control'):
                    raise ValueError('Expected a complete --replay-cache-features run')
                cache_source = Path(previous['feature_replay_source'])
                history = history_source, previous
                report['history_source'] = str(history_source)
            else:
                cache_source = (ROOT / args.replay_cache_features.expanduser()).resolve()
            prior = json.loads((cache_source / 'report.json').read_text())
            if history and (previous['builds'] != prior['builds'] or previous['divergence'] != prior['divergence']):
                raise ValueError('The feature replay and draft cache replay used different builds or verify rounds')
            source = Path(prior['source_run'])
            report['feature_replay_source'] = str(cache_source)
        else:
            source = (ROOT / args.source_run.expanduser()).resolve()
        report['source_run'] = str(source)
        original = json.loads((source / 'report.json').read_text())
        if not original.get('complete') or not original.get('pairs', {}).get('short'):
            raise ValueError('Expected a complete short A/B run')
        control = original['pairs']['short'][0]
        request = encode(dict(prepare_request(ROOT / args.request, 1, 128), cache_prompt=False))
        if hashlib.sha256(request).hexdigest() != original['request_sha256']['short']:
            raise ValueError('Request differs from the original A/B workload')
        env = rocm_env(Path(original['sdk']))
        report['builds'] = original['builds']
        if args.replay_draft_cache:
            ple_source = (ROOT / args.replay_draft_cache.expanduser()).resolve()
            report['cache_replay_source'] = str(ple_source)
            replay_draft_cache(out, source, original, ple_source, request, env, report)
            report['complete'] = True
            return 0
        if args.replay_cache_features or args.replay_cache_with_fixed_history:
            replay_cache_features(out, source, original, cache_source, prior, request, env, report, history)
            report['complete'] = True
            return 0
        if args.probe_target_fusions:
            probe_target_fusions(out, source, original, prior, request, env, report)
            report['complete'] = True
            return 0
        if args.probe_target_rounding:
            run_paths = [(ROOT / path.expanduser()).resolve() for path in args.probe_target_rounding[1:]]
            probe_target_rounding(out, source, original, prior, run_paths, request, env, report)
            report['complete'] = True
            return 0
        if args.probe_first_target_layer:
            probe_first_target_layer(out, source, original, prior, request, env, report)
            report['complete'] = True
            return 0
        if args.trace_target_paths:
            trace_target_paths(out, source, original, source_trace, replay, request, env, report)
            report['complete'] = True
            return 0
        if stage_source and prior['builds'] != original['builds']:
            raise ValueError('Feature replay does not match the original A/B builds')
        traces = {}
        variants = [(case, case) for case in CASES]
        sources = [Path(__file__).resolve().with_name('spec-verify-trace.cpp')]
        if freeze_inputs:
            variants.append(('candidate_frozen', 'candidate'))
            sources.append(sources[0].with_name('spec-draft-features.cpp'))
            report['feature_chunks'] = {}
        if stage_source:
            variants.remove(('candidate', 'candidate'))
        if args.trace_first_divergence:
            variants.append(('candidate_kv_frozen', 'candidate'))
            report['injected_kv_tensors'] = {}
        with tempfile.TemporaryDirectory(prefix='spec-verify-trace-') as scratch:
            library = Path(scratch) / 'libspec-verify-trace.so'
            with (out / 'trace-build.log').open('wb') as log:
                if not stage_source:
                    build_trace(library, sources, log)
                else:
                    for build_case in CASES:
                        build_trace(Path(scratch) / build_case / library.name, sources, log, original['builds'][build_case])
            for case, build_case in variants:
                folder = out / case
                folder.mkdir()
                frozen = case.startswith('candidate_')
                child_env = dict(env)
                if freeze_inputs:
                    key = 'LLAMA_SPEC_DRAFT_FEATURES_REPLAY' if frozen else 'LLAMA_SPEC_DRAFT_FEATURES_RECORD'
                    child_env[key] = str(Path(scratch) / ('baseline.features' if frozen else f'{case}.features'))
                if stage_source:
                    child_env['LLAMA_SPEC_DRAFT_STAGE_TRACE'] = str(folder / 'draft-stages.tsv')
                    child_env['LLAMA_SPEC_DRAFT_PROJECTION'] = str(Path(scratch) / 'projection.bin')
                    child_env['LLAMA_SPEC_DRAFT_ROUNDS'] = str(rounds)
                if args.trace_first_divergence and case in ('baseline', 'candidate_kv_frozen'):
                    mode = 'RECORD' if case == 'baseline' else 'REPLAY'
                    child_env[f'LLAMA_SPEC_DRAFT_KV_{mode}'] = str(Path(scratch) / 'injected-kv.bin')
                preload = Path(scratch) / build_case / library.name if stage_source else library
                session = folder / 'server'
                result, trace = trace_request(folder, (source / f'launch-{build_case}.fish').read_text(),
                                              preload, child_env, original['builds'][build_case], request, case)
                if not frozen and not stage_source:
                    require_same_request(control[build_case]['cold'], result, case)
                if freeze_inputs:
                    log = (session / 'instrumented/trace.log').read_text(errors='replace')
                    end_marker = 'the first draft' if rounds == 1 else f'draft round {rounds}'
                    chunks = re.search(rf'spec draft features: finished ([1-9]\d*) chunks before {end_marker}', log)
                    if not chunks:
                        raise ValueError(f'{case}: missing completed feature snapshot in the server log')
                    report['feature_chunks'][case] = int(chunks[1])
                    if stage_source and frozen:
                        match = re.search(r'^spec draft projection: (\{.*\})$', log, re.M)
                        if not match:
                            raise ValueError('Missing draft projection replay in the server log')
                        projection = json.loads(match[1])
                        if args.trace_first_divergence:
                            report.setdefault('projections', {})[case] = projection
                        else:
                            report['projection'] = projection
                    if args.trace_first_divergence and case in ('baseline', 'candidate_kv_frozen'):
                        kv = re.search(r'spec draft features: finished ([1-9]\d*) injected K/V tensors', log)
                        if not kv:
                            raise ValueError(f'{case}: missing completed injected K/V snapshot in the server log')
                        report['injected_kv_tensors'][case] = int(kv[1])
                traces[case] = load_trace(trace, result['timings']['draft_n'])
                if len(traces[case]['tokens']) < result['usage']['completion_tokens']:
                    raise ValueError(f'{case}: trace did not cover all generated tokens')
                report['runs'][case] = result
                status = ('draft stages recorded' if stage_source else
                          'baseline features replayed through the first draft' if frozen else 'original output reproduced')
                runner.say(f'{case}: {len(traces[case]["rounds"])} verify rounds, {status}')

        count = control['baseline']['cold']['usage']['completion_tokens']
        if args.trace_first_divergence:
            if len(set(report['injected_kv_tensors'].values())) != 1 or len(set(report['feature_chunks'].values())) != 1:
                raise ValueError('Replay tensor or feature chunk counts differ from the baseline')
            report_first_divergence(out, stage_source, prior, traces, report, rounds, position)
            report['complete'] = True
            return 0
        if stage_source:
            report['frozen_comparison'] = compare(traces['baseline'], traces['candidate_frozen'], count)
            report_stages(out, stage_source, prior, traces, report)
            p = report['projection']
            runner.say(f'First draft projection ({p["weight_type"]}): '
                       f'input delta={p["input_delta"]:.6g}, native output delta={p["native_output_delta"]:.6g}, '
                       f'output delta with identical inputs={p["frozen_output_delta"]:.6g}, '
                       f'replay control delta={p["replay_control_delta"]:.6g}')
            if p['weight_type'] == 'q8_0':
                runner.say(f'Reference Q8_1 on the captured inputs: {p["reference_q8_1_code_changes"]} changed codes, '
                           f'{p["reference_q8_1_scale_changes"]} changed scales')
            report['complete'] = True
            return 0

        comparison = report['comparison'] = compare(traces['baseline'], traces['candidate'], count)
        runner.say(f'First different token: {comparison["first_different_token"]}, '
                   f'initial target max probability delta: {comparison["anchor_p_delta"]:.6g}')
        if row := comparison.get('first_different_round'):
            runner.say(f'First changed verify round {row["round"]}: '
                       f'draft {row["draft_tokens"][0]} / {row["draft_tokens"][1]}, '
                       f'accepted {row["accepted_tokens"][0]} / {row["accepted_tokens"][1]}')
            runner.say(f'Shared-prefix probability deltas: draft q={row["shared_prefix_draft_q_delta"]}, '
                       f'target p={row["shared_prefix_target_p_delta"]}')
        if freeze_inputs:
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
