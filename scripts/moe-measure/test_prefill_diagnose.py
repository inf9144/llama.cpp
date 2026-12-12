import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import prefill_diagnose as prefill
import stock_diagnose as stock


class PrefillDiagnoseTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / 'prior'
        self.seed = 42
        self.prompt = [1, 2, 3]
        self.request = prefill.diagnose.greedy_request(self.prompt + [10], 1, self.seed)
        self.template = ('./build-rocm-moe-reference/bin/llama-server --cache-ram 0 '
                         '--spec-draft-n-max 3 --moe-cache-mib 15200,9600 --port 8080\n')
        (self.root / 'moe-server-reference.fish').write_text(self.template)
        self.report = dict(complete=True, draft_max=0, production_controls=True, cache_mib_override='15600,10800',
                           prompt_sha256=prefill.diagnose.digest(self.prompt),
                           greedy={'baseline': [{'tokens': [10, 20]}]},
                           replay_comparisons={'0': {'tokens_equal': True}, '1': {'tokens_equal': False}},
                           binaries={}, replay={})
        for case, token in (('baseline', 20), ('candidate', 21)):
            binary = self.root / case / 'llama-server'
            binary.parent.mkdir()
            binary.write_bytes(case.encode())
            (binary.parent / 'libggml-hip.so').write_bytes(case.encode())
            self.report['binaries'][case] = prefill.diagnose.runtime_provenance(binary)
            self.report['replay'][case] = {'1': self.response(token)}
            replay = self.source / case / 'replay'
            replay.mkdir(parents=True)
            (replay / 'prefix-1-request.json').write_text(json.dumps(self.request))
            (self.source / f'{case}.fish').write_text(prefill.diagnose.launch_text(
                self.template, binary, 0, True, cache_mib=self.report['cache_mib_override']))
        for name, value in (('report', self.report), ('prompt-tokens', self.prompt), ('original-request', {'seed': self.seed})):
            (self.source / f'{name}.json').write_text(json.dumps(value))

    def response(self, token):
        return dict(tokens=[token], timings=dict(prompt_n=len(self.request['prompt']), cache_n=0),
                    completion_probabilities=[dict(id=token, top_logprobs=[
                        dict(id=token, logprob=-0.65), dict(id=41-token, logprob=-0.75)])])

    def test_isolates_each_setting_on_both_builds_with_the_same_frozen_prefix(self):
        calls = []

        @contextlib.contextmanager
        def fake_server(root, folder, launcher, candidate, *, env, note):
            mode, case = folder.parent.name, folder.name
            budget = '0,0' if mode == 'moe-cache-off' else self.report['cache_mib_override']
            text = (self.source / f'{case}.fish').read_text()
            self.assertEqual(root, self.root)
            self.assertEqual(launcher.read_text(), text.replace('--moe-cache-mib 15600,10800', f'--moe-cache-mib {budget}'))
            self.assertEqual(candidate, mode != 'moe-cache-off' and case == 'candidate')
            self.assertEqual(env[prefill.FUSION_FLAG], '1' if mode == 'fusion-off' else '0')
            calls.append((mode, case))
            yield

        def fake_http(folder, name, endpoint, payload):
            self.assertEqual((name, endpoint, payload), ('prefix', 'completion', self.request))
            return self.response(21 if folder.name == 'candidate' and folder.parent.name != 'fusion-off' else 20)

        with (
            mock.patch.object(sys, 'argv', ['prefill_diagnose.py', '--repo', str(self.root), '--source-run', 'prior', '--output', 'out']),
            mock.patch.object(prefill.diagnose.runner, 'port_open', return_value=False),
            mock.patch.object(prefill.diagnose, 'server', fake_server),
            mock.patch.object(prefill.diagnose, 'http', fake_http),
            mock.patch.dict(os.environ, {prefill.FUSION_FLAG: '9'}),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(prefill.main(), 0)
            self.assertEqual(os.environ[prefill.FUSION_FLAG], '9')
        self.assertEqual(calls, [(mode, case) for mode in prefill.MODES for case in prefill.diagnose.CASES])
        actual = json.loads((self.root / 'out/report.json').read_text())
        self.assertEqual(actual['position'], 1)
        self.assertFalse(actual['modes']['default']['tokens_equal'])
        self.assertTrue(actual['modes']['fusion-off']['tokens_equal'])
        self.assertFalse(actual['modes']['fusion-off']['vs_reference']['candidate']['tokens_equal'])
        self.assertFalse(actual['modes']['moe-cache-off']['tokens_equal'])
        self.assertTrue((self.root / 'out-handoff.tar.gz').is_file())

    def test_rejects_changed_libraries_or_requests(self):
        (self.root / 'candidate/libggml-hip.so').write_bytes(b'rebuilt')
        with self.assertRaisesRegex(ValueError, 'candidate runtime differs'):
            prefill.load_launchers(self.root, self.source, self.report)
        (self.source / 'candidate/replay/prefix-1-request.json').write_text(json.dumps(dict(self.request, prompt=[3])))
        with self.assertRaisesRegex(ValueError, 'Source request does not match the frozen prefix'):
            prefill.load_replay(self.source, self.report)

    def test_isolates_rolling_mismatch_when_the_frozen_token_matches(self):
        request = prefill.diagnose.greedy_request(self.prompt, 2, self.seed)
        (self.source / 'original-request.json').write_text(json.dumps({'seed': self.seed, 'max_tokens': 2}))

        def completion(second_token):
            return dict(
                tokens=[10, second_token], timings=dict(prompt_n=len(self.prompt), cache_n=0, draft_n=0),
                completion_probabilities=[self.response(token)['completion_probabilities'][0]
                                          for token in (10, second_token)],
            )

        self.report['replay_comparisons']['1']['tokens_equal'] = True
        for case, token in (('baseline', 20), ('candidate', 21)):
            self.report['greedy'][case] = [completion(token), completion(token)]
            folder = self.source / case / 'greedy'
            folder.mkdir()
            (folder / 'repeat-0-request.json').write_text(json.dumps(request))
        (self.source / 'report.json').write_text(json.dumps(self.report))
        calls = []

        @contextlib.contextmanager
        def fake_server(root, folder, launcher, candidate, *, env, note):
            calls.append((folder.parent.name, folder.name))
            yield

        def fake_http(folder, name, endpoint, payload):
            self.assertEqual((name, endpoint, payload), ('decode', 'completion', request))
            return completion(21 if folder.parent.name == 'moe-cache-off' and folder.name == 'candidate' else 20)

        with (
            mock.patch.object(sys, 'argv', ['prefill_diagnose.py', '--repo', str(self.root), '--source-run', 'prior', '--output', 'out']),
            mock.patch.object(prefill.diagnose.runner, 'port_open', return_value=False),
            mock.patch.object(prefill.diagnose, 'server', fake_server),
            mock.patch.object(prefill.diagnose, 'http', fake_http),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(prefill.main(), 0)
        self.assertEqual(calls, [(mode, case) for mode in ('fusion-off', 'moe-cache-off') for case in prefill.diagnose.CASES])
        report = json.loads((self.root / 'out/report.json').read_text())
        self.assertTrue(report['rolling_decode'])
        self.assertEqual(report['position'], 1)
        self.assertEqual(report['original']['first_different_token'], 1)
        self.assertTrue(report['modes']['fusion-off']['tokens_equal'])
        self.assertEqual(report['modes']['moe-cache-off']['first_different_token'], 1)

    def test_stock_comparison_builds_only_upstream_and_uses_the_same_shard_path(self):
        blob = self.root / 'cached-model-blob'
        blob.touch()
        model = self.root / 'model IQ3_S-00001-of-00002.gguf'
        model.symlink_to(blob)
        builds = dict(baseline='b123-090b6d48c', candidate='b124-fddc375c4', stock=f'b120-{stock.UPSTREAM[:9]}')
        for case in prefill.diagnose.CASES:
            path = self.source / case / 'replay/props.json'
            path.write_text(json.dumps(dict(model_path=str(model), build_info=builds[case])))
        binary = self.root / 'stock-server'
        binary.touch()
        calls = []

        @contextlib.contextmanager
        def fake_server(root, folder, command, candidate, *, env, note, phase, timeout):
            case = folder.name
            self.assertEqual(root, self.root)
            self.assertFalse(candidate)
            self.assertEqual(phase, 'mixed')
            self.assertNotIn('LLAMA_ARG_SPEC_DRAFT_MODEL', env)
            self.assertEqual(env[prefill.FUSION_FLAG], '0')
            self.assertTrue(env['LD_LIBRARY_PATH'].startswith(str(Path(command[0]).parent) + os.pathsep))
            calls.append((case, command[1:]))
            trace = folder / 'instrumented/trace.log'
            trace.parent.mkdir(parents=True)
            (folder / 'props.json').write_text(json.dumps(dict(model_path=str(model), build_info=builds[case])))
            yield
            trace.write_text(''.join(f'new prompt, n_ctx_slot = 262144, n_keep = 0, task.n_tokens = {size}\n'
                                     'cached n_tokens = 0, memory_seq_rm [0, end)\n' for size in (3, 4)))

        def fake_http(folder, name, endpoint, payload, *, timeout):
            self.assertEqual(endpoint, 'completion')
            self.assertEqual(payload, self.request if name == 'prefix' else prefill.diagnose.greedy_request(self.prompt, 32, self.seed))
            data = self.response(20 if folder.name == 'baseline' else 21)
            data['timings']['prompt_n'] = len(payload['prompt'])
            return data

        with (
            mock.patch.object(sys, 'argv', ['stock_diagnose.py', '--source-run', 'prior', '--rocm', '/test/rocm-10.1']),
            mock.patch.object(stock, 'ROOT', self.root),
            mock.patch.object(stock, 'build_stock', return_value=binary) as build,
            mock.patch.object(stock, 'build_id', return_value=builds['stock']),
            mock.patch.object(stock, 'rocm_env', return_value={'ROCM_PATH': '/test/rocm-10.1', 'LLAMA_ARG_SPEC_DRAFT_MODEL': 'wrong'}),
            mock.patch.object(stock.runner, 'port_open', return_value=False),
            mock.patch.object(stock.diag, 'server', fake_server),
            mock.patch.object(stock.diag, 'http', fake_http),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(stock.main(), 0)
        build.assert_called_once()
        self.assertEqual(build.call_args.args[2], 28)
        self.assertEqual([case for case, _ in calls], list(stock.CASES))
        flags = calls[0][1]
        self.assertTrue(all(flags == opts for _, opts in calls))
        self.assertEqual(flags[flags.index('--model') + 1], str(model))
        self.assertEqual(flags[flags.index('--spec-type') + 1], 'none')
        self.assertEqual(flags[flags.index('--moe-cache-mib') + 1], '0')
        result = json.loads(next(self.root.glob('results/*/report.json')).read_text())
        self.assertTrue(result['matching_prefill_batches'])
        self.assertTrue(result['comparisons']['stock-candidate']['prefix']['tokens_equal'])
        self.assertFalse(result['comparisons']['stock-baseline']['prefix']['tokens_equal'])


if __name__ == '__main__':
    unittest.main()
