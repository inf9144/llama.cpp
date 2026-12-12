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


if __name__ == '__main__':
    unittest.main()
