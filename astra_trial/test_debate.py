"""CPU integration tests; synthetic timings are never experimental results."""
import json
from pathlib import Path
import tempfile
import unittest

from runner import parser, run_trial, ROOT


class Client:
    calls = 0
    total_tokens = 0
    usage_complete = True

    def __init__(self, code):
        self.code, self.roles, self.prompts = code, [], []

    def call(self, prompt, role, seed):
        self.roles.append(role)
        self.prompts.append(prompt)
        self.calls += 1
        self.total_tokens += 100
        value = {'code': self.code} if role == 'coder' else {'suggestions': 'Keep indexing', 'verdict': 'revise', 'objections': [{'claim': 'alignment', 'reason': 'not proven', 'check': 'inspect'}]}
        return {'text': json.dumps(value)}


class Evaluator:
    calls = 0
    compile_seconds = 0

    def evaluate(self, code, label, phase):
        self.calls += 1
        return {'correct': True, 'latency_us': 10, 'baseline_latency_us': 20, 'status': 'ok'}


class DebateTests(unittest.TestCase):
    def run_case(self, debate, budget=0, evaluator=None):
        with tempfile.TemporaryDirectory() as directory:
            args = parser().parse_args(['--family', 'silu', '--variant', 'relay', '--output', directory,
                '--rounds', '1', '--historical-bank', str(ROOT / 'results/astra-qwen-dev02/source-silu/source_bank.json'),
                '--token-budget', str(budget)] + (['--debate'] if debate else []))
            client = Client('synthetic CUDA placeholder, not executed')
            evaluator = evaluator or Evaluator()
            result = run_trial(args, client=client, evaluator=evaluator)
            files = {p.name: p.read_text() for p in Path(directory).glob('*.json')}
            return result, client, evaluator, files

    def test_debate_is_before_code_and_persisted(self):
        result, client, _, files = self.run_case(True)
        self.assertEqual(client.roles, ['strategist', 'critic', 'strategist', 'coder', 'tester', 'benchmarker'])
        self.assertIn('alignment', client.prompts[2])
        self.assertIn('v2-critique.json', files)
        self.assertIn('v2-debate-resolution.json', files)
        self.assertEqual(result['generated_candidates'], 1)
        self.assertEqual(result['correct_generated_candidates'], 1)

    def test_control_unchanged(self):
        result, client, _, files = self.run_case(False)
        self.assertEqual(client.roles, ['strategist', 'coder', 'tester', 'benchmarker'])
        self.assertNotIn('v2-critique.json', files)
        self.assertTrue(result['correct'])

    def test_budget_stops_debate_but_validates_fallback(self):
        result, client, evaluator, _ = self.run_case(True, 200)
        self.assertEqual(client.roles, ['strategist', 'critic'])
        self.assertEqual(result['generated_candidates'], 0)
        self.assertEqual(result['stop_reason'], 'token_budget')
        self.assertEqual(evaluator.calls, 2)
        self.assertTrue(result['correct'])
        self.assertEqual(result['best_version'], 'v1')

    def test_budget_after_generation_keeps_candidate(self):
        result, client, evaluator, _ = self.run_case(True, 400)
        self.assertEqual(client.roles, ['strategist', 'critic', 'strategist', 'coder'])
        self.assertEqual(result['generated_candidates'], 1)
        self.assertEqual(result['correct_generated_candidates'], 1)
        self.assertEqual(result['stop_reason'], 'token_budget')
        self.assertEqual(evaluator.calls, 3)

    def test_debate_cannot_override_failed_execution(self):
        class FailedCandidate(Evaluator):
            def evaluate(self, code, label, phase):
                report = super().evaluate(code, label, phase)
                if phase == 'search':
                    report.update(correct=False, latency_us=None, status='failed')
                return report
        result, _, _, _ = self.run_case(True, evaluator=FailedCandidate())
        self.assertEqual(result['correct_generated_candidates'], 0)
        self.assertEqual(result['best_version'], 'v1')
        self.assertTrue(result['correct'])


if __name__ == '__main__':
    unittest.main()
