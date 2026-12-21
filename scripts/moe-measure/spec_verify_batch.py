#!/usr/bin/env python3
"""Collect DFlash2 verify, replay and tensor evidence from existing short A/B builds."""

import argparse
from contextlib import contextmanager
import datetime
import hashlib
import json
from pathlib import Path
import re
import tempfile

import spec_verify_diagnose as verify
from rocm_build import ROOT, rocm_env
from rollback_ab import encode, prepare_request

runner = verify.runner
SCRIPTS = Path(__file__).resolve().parent
TRACE_SOURCE = SCRIPTS / 'spec-verify-trace.cpp'


@contextmanager
def step(report, label):
    report['steps'][label] = 'running'
    try:
        yield
    except Exception as exc:
        report['steps'][label] = 'failed'
        report['errors'][label] = f'{type(exc).__name__}: {exc}'
        runner.say(f'{label}: {report["errors"][label]}')
    else:
        report['steps'][label] = 'complete'


def decision(comparison):
    row = comparison.get('first_different_round')
    if row is None:
        return None
    changes = [verify.diag.first_difference(*row[key]) for key in ('draft_tokens', 'accepted_tokens')]
    return dict(round=row['round'], position=min(i for i in changes if i is not None))


def check_control(native, observed, rounds):
    comparison = verify.compare(native, observed, len(native['tokens']))
    rows = comparison['shared_rounds'][:rounds]
    deltas = [comparison['anchor_p_delta']]
    for row in rows:
        deltas.extend(row['shared_prefix_draft_q_delta'])
        deltas.extend(row['shared_prefix_target_p_delta'])
    delta = max(deltas)
    matches = comparison['anchor_tokens'][0] == comparison['anchor_tokens'][1] and len(rows) == rounds and all(
        row[key][0] == row[key][1] for row in rows for key in ('draft_tokens', 'accepted_tokens', 'target_samples'))
    return dict(passed=matches and delta <= verify.STAGE_PROBABILITY_TOLERANCE,
                same_decisions=matches, compared_rounds=len(rows), max_probability_delta=delta)


def feature_marker(log, rounds):
    ending = 'the first draft' if rounds == 1 else f'draft round {rounds}'
    marker = re.search(rf'^spec draft features: finished ([1-9]\d*) chunks before {ending}$', log, re.M)
    if not marker:
        raise ValueError(f'Feature tape did not finish through round {rounds}. See the server log.')
    return int(marker[1])


def kv_marker(log):
    marker = re.search(r'^spec draft features: finished ([1-9]\d*) injected K/V tensors$', log, re.M)
    if not marker:
        raise ValueError('Injected K/V tape did not finish. See the server log.')
    return int(marker[1])


def collect(out, source, original, request, env, report):
    builds = original['builds']
    expected = original['pairs']['short'][0]
    launches = {case: (source / f'launch-{case}.fish').read_text() for case in verify.CASES}
    env = {key: value for key, value in env.items()
           if not key.startswith(('LLAMA_SPEC_', 'LLAMA_TARGET_TRACE_'))}

    def run(label, case, library, **options):
        folder = out / label
        folder.mkdir()
        result, path = verify.trace_request(folder, launches[case], library, dict(env, **options),
                                            builds[case], request, label, startup_timeout=120)
        report['runs'][label] = result
        trace = verify.load_trace(path, result['timings']['draft_n'])
        if len(trace['tokens']) < result['usage']['completion_tokens']:
            raise ValueError('The verify trace did not cover all generated tokens')
        log = (folder / 'server/instrumented/trace.log').read_text(errors='replace')
        runner.say(f'{label}: {len(trace["rounds"])} Verify-Runden')
        return trace, log

    def validate(label, case, native, trace, rounds):
        verify.require_same_request(expected[case]['cold'], report['runs'][label], label)
        control = report['controls'][label] = check_control(native[case], trace, rounds)
        if not control['passed']:
            raise ValueError(f'Instrumentation changed the native verify trace through round {rounds}')

    with tempfile.TemporaryDirectory(prefix='spec-verify-batch-', dir=out.parent) as tmp:
        scratch = Path(tmp)
        libraries = {}
        native = {}
        with (out / 'trace-build.log').open('wb') as log:
            for case in verify.CASES:
                with step(report, f'native-{case}'):
                    library = scratch / case / 'libspec-verify.so'
                    files = [TRACE_SOURCE, SCRIPTS / 'spec-draft-features.cpp']
                    headers = ()
                    if case == 'candidate':
                        files.append(SCRIPTS / 'spec-draft-history.cpp')
                        headers = ('common/speculative.h', 'common/common.h', 'include/llama-cpp.h')
                    verify.build_trace(library, files, log, builds[case], headers)
                    libraries[case] = library
                    label = f'native-{case}'
                    trace, _ = run(label, case, library)
                    verify.require_same_request(expected[case]['cold'], report['runs'][label], label)
                    native[case] = trace
            if len(native) != len(verify.CASES):
                return

            count = expected['baseline']['cold']['usage']['completion_tokens']
            comparison = report['native_comparison'] = verify.compare(native['baseline'], native['candidate'], count)
            selected = report['decision'] = decision(comparison)
            rounds = selected['round'] if selected else 1
            if selected:
                runner.say(f'Erste abweichende Verify-Entscheidung in Runde {rounds}, Position {selected["position"] + 1}')
                report['native_decision'] = verify.compare_draft_row(native['baseline'], native['candidate'],
                                                                     rounds, selected['position'])
                capture_replays(out, scratch, run, validate, libraries, native, selected, report)
            else:
                runner.say('Die nativen Traces haben keine gemeinsame Verify-Runde mit abweichender Entscheidung')

            targets = {}
            for case in verify.CASES:
                label = f'target-{case}'
                with step(report, label):
                    library = scratch / label / 'libtarget-trace.so'
                    verify.build_trace(library, [TRACE_SOURCE, SCRIPTS / 'target-tensor-trace.cpp'], log, builds[case])
                    path = out / label / 'target-stages.tsv'
                    trace, _ = run(label, case, library, LLAMA_TARGET_TRACE_FILE=str(path),
                                   LLAMA_TARGET_TRACE_READY=str(out / label / 'verify.jsonl'),
                                   LLAMA_TARGET_TRACE_EXTENDED='1')
                    samples = verify.read_trace(path)
                    validate(label, case, native, trace, rounds)
                    targets[case] = samples
            if len(targets) == len(verify.CASES):
                report['target_tensors'] = verify.compare_tensors(targets['baseline'], targets['candidate'])


def capture_replays(out, scratch, run, validate, libraries, native, selected, report):
    rounds = selected['round']
    features, kv = (str(scratch / name) for name in ('baseline.features', 'baseline.kv'))
    projection = str(out / 'reference-projection.bin')
    options = dict(LLAMA_SPEC_DRAFT_MATCH_PREFIX='1', LLAMA_SPEC_DRAFT_ROUNDS=str(rounds))
    stage_options = dict(LLAMA_SPEC_DRAFT_PROJECTION=projection, LLAMA_SPEC_DRAFT_STAGE_EARLY='1')
    history = out / 'draft-history.txt'
    if rounds > 1:
        with step(report, 'draft-history'):
            verify.write_draft_history(history, native['candidate'], native['baseline'], rounds - 1)
        if report['steps']['draft-history'] == 'failed':
            return

    def capture_reference(label, **probe):
        trace, log = run(label, 'baseline', libraries['baseline'], **options, **probe,
                         LLAMA_SPEC_DRAFT_FEATURES_RECORD=features)
        validate(label, 'baseline', native, trace, rounds)
        chunks = feature_marker(log, rounds)
        layer_match = re.search(r'DFlash extract_layers\s*=\s*(\[[\d, ]+\])', log)
        if not layer_match:
            raise ValueError('Missing the DFlash target layers in the baseline log')
        return chunks, json.loads(layer_match[1]), log

    baseline = None
    reference = None
    label = 'reference-features'
    with step(report, label):
        chunks, layers, log = capture_reference(label, **stage_options, LLAMA_SPEC_DRAFT_KV_RECORD=kv,
                                                LLAMA_SPEC_DRAFT_STAGE_TRACE=str(out / label / 'draft-stages.tsv'))
        tensors = kv_marker(log)
        baseline = verify.read_trace(out / label / 'draft-stages.tsv')
        reference = chunks, layers
    if baseline is None:
        # A tensor callback can break a fusion. Keep a plain feature replay available in that case.
        with step(report, 'reference-features-only'):
            chunks, layers, _ = capture_reference('reference-features-only')
            reference = chunks, layers
    if reference is None:
        return
    chunks, layers = reference
    report['target_layers'] = layers
    report['feature_chunks'] = chunks
    if rounds > 1:
        options['LLAMA_SPEC_DRAFT_HISTORY'] = str(history)
    cases = [
        ('candidate-feature-deltas', {'LLAMA_SPEC_DRAFT_COMPARE_LAYERS': str(len(layers))}),
        ('candidate-reference-features', {}),
    ]
    if baseline is not None:
        report['injected_kv_tensors'] = tensors
        options.update(stage_options)
        cases.append(('candidate-reference-features-kv', {'LLAMA_SPEC_DRAFT_KV_REPLAY': kv}))
    for label, probe in cases:
        with step(report, label):
            if baseline is not None:
                probe['LLAMA_SPEC_DRAFT_STAGE_TRACE'] = str(out / label / 'draft-stages.tsv')
            trace, log = run(label, 'candidate', libraries['candidate'], **options, **probe,
                             LLAMA_SPEC_DRAFT_FEATURES_REPLAY=features)
            entry = report['replays'][label] = verify.compare_draft_row(native['baseline'], trace, rounds,
                                                                       selected['position'])
            previous = entry['history_control'] = check_control(native['candidate'], trace, rounds - 1)
            if not previous['passed']:
                raise ValueError('The replay changed the preceding native candidate verify history')
            if rounds > 1:
                if f'spec draft history: replayed {rounds - 1} rounds\n' not in log:
                    raise ValueError('The draft history was not applied through the preceding round')
            if feature_marker(log, rounds) != chunks:
                raise ValueError('Feature chunk count differs from the baseline')
            if 'LLAMA_SPEC_DRAFT_KV_REPLAY' in probe and kv_marker(log) != tensors:
                raise ValueError('Injected K/V tensor count differs from the baseline')
            if 'LLAMA_SPEC_DRAFT_COMPARE_LAYERS' in probe:
                validate(label, 'candidate', native, trace, rounds)
                entry['layer_feature_deltas'] = verify.measure_feature_error(log, layers, chunks)
            if baseline is not None:
                match = re.search(r'^spec draft projection: (\{.*\})$', log, re.M)
                if not match:
                    raise ValueError('Missing the same-input projection comparison')
                entry['projection'] = json.loads(match[1])
                entry['stage_differences'] = verify.compare_tensors(baseline, verify.read_trace(out / label / 'draft-stages.tsv'))
            details = f'q delta={entry["q_delta"]:.6g}, p delta={entry["p_delta"]}' if entry['comparable'] else entry['reason']
            runner.say(f'{label}: {details}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run', type=Path, required=True, help='Completed short upstream_ab.py run')
    parser.add_argument('--request', type=Path, default=Path('moe-first-request.json'))
    args = parser.parse_args()
    source = (ROOT / args.source_run.expanduser()).resolve()
    out = ROOT / 'results' / f'moe-spec-batch-{datetime.datetime.now():%Y%m%d-%H%M%S-%f}'
    out.mkdir(parents=True)
    report = dict(complete=False, source_run=str(source), builds={}, runs={}, controls={}, replays={}, steps={}, errors={})
    try:
        original = json.loads((source / 'report.json').read_text())
        if not original.get('complete') or not original.get('pairs', {}).get('short'):
            raise ValueError('Expected a complete short A/B run')
        report['builds'] = original['builds']
        report['revisions'] = original['revisions']
        request = encode(dict(prepare_request(ROOT / args.request.expanduser(), 1, 128), cache_prompt=False))
        digest = hashlib.sha256(request).hexdigest()
        if digest != original['request_sha256']['short']:
            raise ValueError('Request differs from the original A/B workload')
        report['request_sha256'] = digest
        if runner.port_open():
            raise ValueError('Port 8080 is occupied')
        env = rocm_env(Path(original['sdk']))
        runner.say(f'Bis zu acht kurze Läufe mit {original["builds"]}')
        collect(out, source, original, request, env, report)
        report['complete'] = not report['errors']
    except (Exception, KeyboardInterrupt) as exc:
        report['errors']['batch'] = f'{type(exc).__name__}: {exc}'
        runner.say(f'Diagnose unvollständig. {report["errors"]["batch"]}')
    finally:
        runner.json_write(out / 'report.json', report)
        runner.say(f'Handoff: {runner.archive_suite(out)}')
    return int(not report['complete'])


if __name__ == '__main__':
    raise SystemExit(main())
