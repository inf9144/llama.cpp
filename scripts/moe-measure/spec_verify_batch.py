#!/usr/bin/env python3
"""Collect DFlash2 verify, replay and tensor evidence from existing short A/B builds."""

import argparse
from contextlib import contextmanager
import datetime
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import tempfile

import spec_verify_diagnose as verify
from rocm_build import ROOT, rocm_env
from rollback_ab import encode, prepare_request

runner = verify.runner
SCRIPTS = Path(__file__).resolve().parent
TRACE_SOURCE = SCRIPTS / 'spec-verify-trace.cpp'
BOUNDARY_TENSORS = ('l_last-29', 'l_last-30', 'l_last-36', 'l_last-46')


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


def selected_features(log, chunks, layers, scope, mask):
    rows = re.findall(r'^spec draft feature selection: (prefill|verify) ([1-9]\d*) ([01]) ([01]+)$', log, re.M)
    if len(rows) != chunks:
        raise ValueError('Feature selection did not cover all recorded chunks')
    counts = {phase: dict(total_rows=0, replaced_rows=0) for phase in ('prefill', 'verify')}
    for phase, size, applied, recorded in rows:
        expected = '1' in mask and scope in ('all', phase)
        if recorded != mask or (applied == '1') != expected:
            raise ValueError('The feature selection differs from the requested phase or layers')
        counts[phase]['total_rows'] += int(size)
        if expected:
            counts[phase]['replaced_rows'] += int(size)
    if '1' in mask and not any(value['replaced_rows'] for value in counts.values()):
        raise ValueError(f'No {scope} feature rows were available to replace')
    return dict(scope=scope, layers=[layer for layer, bit in zip(layers, mask, strict=True) if bit == '1'],
                rows=counts)


def boundary_summary(log, prompt_tokens, mode, *, sweep=False):
    markers = list(re.finditer(r'^spec target boundary: batch=(\d+) tokens=([1-9]\d*)$', log, re.M))
    counts = [int(marker[2]) for marker in markers]
    if ([int(marker[1]) for marker in markers] != list(range(len(markers))) or sum(counts) != prompt_tokens or
            f'spec target boundary: completed {len(markers)} batches for {prompt_tokens} tokens\n' not in log):
        raise ValueError('The target boundary trace did not cover the original prefill')
    names = BOUNDARY_TENSORS
    result = dict(batch_tokens=counts)
    if sweep:
        plans = re.findall(r'^spec target sweep: points (.+)$', log, re.M)
        if len(plans) != len(markers) or len(set(plans)) != 1:
            raise ValueError('The target sweep did not cover the same blocks in each prompt batch')
        names = tuple(plans[0].split())
        expected = ['hc_init']
        for layer in range(47):
            if f'post-ple-{layer}' in names:
                expected.append(f'post-ple-{layer}')
            expected.extend(f'{stage}-{layer}' for stage in ('attention', 'post-attn', 'ffn', 'l_last'))
        if list(names) != expected:
            raise ValueError('The target sweep did not expose all 47 layers in graph order')
        result['points'] = names
    if mode == 'record':
        return result

    details = []
    for i, marker in enumerate(markers):
        end = markers[i + 1].start() if i + 1 < len(markers) else len(log)
        rows = re.findall(r'^spec first layer tensor: (\S+) (\d+) (\d+) (\S+) (\S+) (\S+) ([01])$',
                          log[marker.end():end], re.M)
        if sorted(row[0] for row in rows) != sorted(names):
            raise ValueError(f'Target boundary batch {i} has incomplete tensor comparisons')
        stats = {}
        for name, count, changed, error, norm, peak, restored_flag in rows:
            restored = restored_flag == '1'
            restore_point = (name == 'hc_init' or name.startswith(('post-ple-', 'post-attn-', 'l_last-'))) if sweep else name == BOUNDARY_TENSORS[0]
            if restored != (mode == 'replay' and restore_point):
                raise ValueError(f'Target boundary replay did not use the requested layer in batch {i}')
            stats[name] = dict(elements=int(count), changed=int(changed), squared_error=float(error),
                               squared_norm=float(norm), max_abs=float(peak), restored_after_measurement=restored)
        details.append(stats)
    summaries = {}
    for name in names:
        data = [batch[name] for batch in details]
        norm = sum(d['squared_norm'] for d in data)
        summaries[name] = dict(relative_l2=math.sqrt(sum(d['squared_error'] for d in data) / norm) if norm else None,
                               max_abs=max(d['max_abs'] for d in data))
    result.update(batch_tensors=details, tensors=summaries)
    return result


def capture_target_boundary(scratch, run, validate, libraries, native, selected, report, *, sweep=False):
    report['target_sweep' if sweep else 'target_boundary'] = results = {}
    prompt_tokens = report['runs']['native-baseline']['timings']['prompt_n']
    count = report['runs']['native-baseline']['usage']['completion_tokens']
    tape = scratch / 'boundary'
    tape.mkdir()
    cases = (('target-boundary-reference', 'baseline', 'record'),
             ('target-boundary-native', 'candidate', 'compare'),
             ('target-boundary-replay', 'candidate', 'replay'))
    for label, case, mode in cases:
        with step(report, label):
            options = dict(LLAMA_SPEC_BOUNDARY_TAPE=str(tape), LLAMA_SPEC_BOUNDARY_MODE=mode,
                           LLAMA_SPEC_BOUNDARY_PROMPT_TOKENS=str(prompt_tokens))
            if sweep:
                options['LLAMA_SPEC_BOUNDARY_SWEEP'] = '1'
            trace, log = run(label, case, libraries[case], **options)
            entry = results[label] = boundary_summary(log, prompt_tokens, mode, sweep=sweep)
            out_count = report['runs'][label]['usage']['completion_tokens']
            entry['first_different_output_token'] = verify.diag.first_difference(native['baseline']['tokens'][:count],
                                                                                 trace['tokens'][:out_count])
            entry['decision'] = verify.compare_draft_row(native['baseline'], trace, selected['round'], selected['position'])
            if mode != 'replay':
                validate(label, case, native, trace, selected['round'])
            if mode != 'record':
                reference = results['target-boundary-reference']
                if entry['batch_tokens'] != reference['batch_tokens'] or entry.get('points') != reference.get('points'):
                    raise ValueError('Candidate target batches differ from the reference prefill')
                metrics = {name: d['relative_l2'] for name, d in entry['tensors'].items() if d['relative_l2'] is not None}
                if sweep and mode == 'replay':
                    for prefix in ('post-ple-', 'attention-', 'post-attn-', 'ffn-', 'l_last-'):
                        largest = sorted((name for name in metrics if name.startswith(prefix)),
                                         key=metrics.get, reverse=True)[:5]
                        runner.say(f'{label}: ' + ', '.join(f'{name}={metrics[name]:.3%}' for name in largest))
                    displayed = ['hc_init', 'l_last-0', 'l_last-29', 'l_last-46']
                elif sweep:
                    displayed = [f'l_last-{layer}' for layer in (0, 6, 16, 26, 29, 30, 36, 46)]
                else:
                    displayed = list(metrics)
                errors = ', '.join(f'{name}={metrics[name]:.3%}' for name in displayed if name in metrics)
                row = entry['decision']
                decision_info = f'q delta={row["q_delta"]:.6g}, p delta={row["p_delta"]}' if row['comparable'] else row['reason']
                runner.say(f'{label}: relative L2 {errors}. {decision_info}')
        if mode == 'record' and (label not in results or (not sweep and report['steps'][label] != 'complete')):
            return


def collect(out, source, original, request, env, report, *, previous=None, boundary=False, sweep=False):
    builds = original['builds']
    expected = original['pairs']['short'][0]
    launches = {case: (source / f'launch-{case}.fish').read_text() for case in verify.CASES}
    env = {key: value for key, value in env.items()
           if not key.startswith(('LLAMA_SPEC_', 'LLAMA_TARGET_TRACE_'))}

    def run(label, case, library, **options):
        folder = out / label
        folder.mkdir()
        timeouts = dict(startup_timeout=120)
        if sweep:
            timeouts['request_timeout'] = 600
        result, path = verify.trace_request(folder, launches[case], library, dict(env, **options),
                                            builds[case], request, label, **timeouts)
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
                label = f'native-{case}'
                with step(report, label):
                    library = scratch / case / 'libspec-verify.so'
                    probe = 'spec-first-target-layer.cpp' if boundary else 'spec-draft-features.cpp'
                    files = [TRACE_SOURCE, SCRIPTS / probe]
                    headers = ()
                    if case == 'candidate' and not boundary:
                        files.append(SCRIPTS / 'spec-draft-history.cpp')
                        headers = ('common/speculative.h', 'common/common.h', 'include/llama-cpp.h')
                    verify.build_trace(library, files, log, builds[case], headers)
                    libraries[case] = library
                    if previous is None:
                        trace, _ = run(label, case, library)
                    else:
                        folder, recorded = previous
                        result = report['runs'][label] = recorded['runs'][label]
                        trace = verify.load_trace(folder / label / 'verify.jsonl', result['timings']['draft_n'])
                        if len(trace['tokens']) < result['usage']['completion_tokens']:
                            raise ValueError(f'{label}: the prior trace is incomplete')
                        (out / label).mkdir()
                        shutil.copyfile(folder / label / 'verify.jsonl', out / label / 'verify.jsonl')
                    verify.require_same_request(expected[case]['cold'], report['runs'][label], label)
                    native[case] = trace
            if len(native) != len(verify.CASES):
                return

            count = expected['baseline']['cold']['usage']['completion_tokens']
            comparison = report['native_comparison'] = verify.compare(native['baseline'], native['candidate'], count)
            selected = report['decision'] = decision(comparison)
            if previous is not None and selected != previous[1]['decision']:
                raise ValueError('The reused traces do not reproduce the prior verify decision')
            rounds = selected['round'] if selected else 1
            if selected:
                runner.say(f'Erste abweichende Verify-Entscheidung in Runde {rounds}, Position {selected["position"] + 1}')
                report['native_decision'] = verify.compare_draft_row(native['baseline'], native['candidate'],
                                                                     rounds, selected['position'])
                if boundary:
                    capture_target_boundary(scratch, run, validate, libraries, native, selected, report, sweep=sweep)
                else:
                    capture_replays(out, scratch, run, validate, libraries, native, selected, report,
                                    isolate=previous is not None)
            else:
                runner.say('Die nativen Traces haben keine gemeinsame Verify-Runde mit abweichender Entscheidung')

            if previous is not None:
                return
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


def capture_replays(out, scratch, run, validate, libraries, native, selected, report, *, isolate=False):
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
    if not isolate:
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
    if isolate:
        width = len(layers)
        all_layers = '1' * width
        selections = [
            ('candidate-no-feature-changes', 'all', '0' * width),
            ('candidate-reference-features', 'all', all_layers),
            ('candidate-prefill-features', 'prefill', all_layers),
        ]
        if rounds > 1:
            selections.append(('candidate-verify-features', 'verify', all_layers))
        if width > 1:
            early = (width + 1) // 2
            late = width - early
            selections.extend([
                ('candidate-prefill-early-layers', 'prefill', '1' * early + '0' * late),
                ('candidate-prefill-late-layers', 'prefill', '0' * early + '1' * late),
            ])
        cases = [(name, dict(LLAMA_SPEC_DRAFT_FEATURE_SCOPE=scope, LLAMA_SPEC_DRAFT_FEATURE_MASK=mask))
                 for name, scope, mask in selections]
    else:
        cases = [
            ('candidate-feature-deltas', {'LLAMA_SPEC_DRAFT_COMPARE_LAYERS': str(len(layers))}),
            ('candidate-reference-features', {}),
        ]
    if baseline is not None:
        report['injected_kv_tensors'] = tensors
        options.update(stage_options)
        cases.append(('candidate-reference-features-kv', {'LLAMA_SPEC_DRAFT_KV_REPLAY': kv}))
    baseline_count = report['runs']['native-baseline']['usage']['completion_tokens']
    for label, probe in cases:
        with step(report, label):
            if baseline is not None:
                probe['LLAMA_SPEC_DRAFT_STAGE_TRACE'] = str(out / label / 'draft-stages.tsv')
            trace, log = run(label, 'candidate', libraries['candidate'], **options, **probe,
                             LLAMA_SPEC_DRAFT_FEATURES_REPLAY=features)
            entry = report['replays'][label] = verify.compare_draft_row(native['baseline'], trace, rounds,
                                                                       selected['position'])
            count = report['runs'][label]['usage']['completion_tokens']
            entry['first_different_output_token'] = verify.diag.first_difference(native['baseline']['tokens'][:baseline_count],
                                                                                 trace['tokens'][:count])
            entry['verify_rounds'] = len(trace['rounds'])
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
            if isolate:
                entry['feature_selection'] = selected_features(log, chunks, layers, probe['LLAMA_SPEC_DRAFT_FEATURE_SCOPE'],
                                                               probe['LLAMA_SPEC_DRAFT_FEATURE_MASK'])
                if label == 'candidate-no-feature-changes':
                    validate(label, 'candidate', native, trace, rounds)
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
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--source-run', type=Path, help='Completed short upstream_ab.py run')
    inputs.add_argument('--isolate-features', type=Path, metavar='BATCH_RUN',
                        help='Reuse a previous batch and replay prompt, verify and layer subsets')
    inputs.add_argument('--probe-target-boundary', type=Path, metavar='BATCH_RUN',
                        help='Reuse a previous batch and replay the target residual entering layer 30')
    inputs.add_argument('--probe-target-sweep', type=Path, metavar='BATCH_RUN',
                        help='Measure each attention, PLE and FFN block with the reference residual as input')
    parser.add_argument('--request', type=Path, default=Path('moe-first-request.json'))
    args = parser.parse_args()
    out = ROOT / 'results' / f'moe-spec-batch-{datetime.datetime.now():%Y%m%d-%H%M%S-%f}'
    out.mkdir(parents=True)
    report = dict(complete=False, builds={}, runs={}, controls={}, replays={}, steps={}, errors={})
    try:
        previous = None
        batch_run = args.isolate_features or args.probe_target_boundary or args.probe_target_sweep
        if batch_run:
            folder = (ROOT / batch_run.expanduser()).resolve()
            prior = json.loads((folder / 'report.json').read_text())
            if not prior.get('decision'):
                raise ValueError('Expected a previous diagnostic batch with a shared verify decision to replay')
            source = Path(prior['source_run'])
            previous = folder, prior
            report['previous_batch'] = str(folder)
        else:
            source = (ROOT / args.source_run.expanduser()).resolve()
        report['source_run'] = str(source)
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
        if previous and (prior['builds'] != report['builds'] or prior['revisions'] != report['revisions'] or
                         prior['request_sha256'] != digest):
            raise ValueError('Previous verify traces differ from the original workload or runtime builds')
        if runner.port_open():
            raise ValueError('Port 8080 is occupied')
        env = rocm_env(Path(original['sdk']))
        if args.probe_target_sweep:
            description = 'Drei Läufe für alle 47 Target-Layer bis zum letzten DFlash2-Feature. Die nativen Traces werden wiederverwendet.'
        elif args.probe_target_boundary:
            description = 'Drei kurze Läufe für den Eingang von Layer 30. Die nativen Traces werden wiederverwendet.'
        else:
            description = 'Bis zu sieben kurze Läufe. Die nativen Traces werden wiederverwendet.' if previous else 'Bis zu acht kurze Läufe.'
        runner.say(f'{description} Builds {original["builds"]}')
        collect(out, source, original, request, env, report, previous=previous,
                boundary=args.probe_target_boundary is not None or args.probe_target_sweep is not None,
                sweep=args.probe_target_sweep is not None)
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
