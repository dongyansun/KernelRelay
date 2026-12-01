"""Synthetic trace reconstruction tests; fixtures are never pilot observations."""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

SPEC = importlib.util.spec_from_file_location('pilot_curves', Path(__file__).resolve().parents[1] / 'figures/gen_fig_pilot_curves.py')
curves = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(curves)


class PilotCurvesTest(unittest.TestCase):
    def extract(self, history, transitions=(), seed=None, **overrides):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            def write(relative, value):
                path = root / relative; path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(value))
            write('runtime_reference/result.json', {'correct': True, 'latency_us': 10})
            write('history.json', history); write('transitions.json', list(transitions))
            if seed:
                write('retrieved_source/result.json', seed)
            run = dict(run_id='synthetic', task_id='rms_shape', variant='M1', repeat=0,
                       phase='development', status='complete', search_elapsed_s=60,
                       tokens=300, candidate_attempts=2, _source_file=str(root / 'result.json'),
                       baseline_latency_us=20, search_baseline_latency_us=10)
            run.update(overrides)
            return curves.extract_trace(run)

    def test_seed_is_not_zero_cost_and_remeasurement_replaces_stale_latency(self):
        history = [dict(candidate=1, correct=False, tokens=100, elapsed_s=20),
                   dict(candidate=2, correct=True, latency_us=8, tokens=250, elapsed_s=50)]
        transition = dict(child_candidate_id='candidate-02', parent_code_hash='seed',
                          child_code_hash='child', paired_valid=True,
                          measured={'before_latency_us': 9})
        rows, skipped, _ = self.extract(history, [transition],
                                       {'correct': True, 'code_sha256': 'seed', 'latency_us': 5})
        self.assertEqual(skipped, [])
        self.assertEqual([r['elapsed_s'] for r in rows], [20, 50, 60])
        self.assertEqual([r['best_search_latency_us'] for r in rows], [5, 8, 8])
        self.assertEqual([r['best_search_speedup'] for r in rows], [2, 1.25, 1.25])
        self.assertEqual(rows[-1]['checkpoint'], 'search_end')

    def test_failed_runs_keep_blank_performance_and_unknown_tokens(self):
        rows, skipped, _ = self.extract([
            dict(candidate=1, status='model_format_failed'),
            dict(candidate=2, correct=False, tokens=None, elapsed_s=50)],
            variant='M0', tokens=None, tokens_complete=False)
        self.assertEqual(len(skipped), 1)
        self.assertTrue(all(r['best_search_speedup'] is None for r in rows))
        self.assertTrue(all(r['tokens'] is None for r in rows))

    def test_pair_rejection_removes_previously_valid_same_code(self):
        transition = dict(child_candidate_id='candidate-01', child_code_hash='seed', paired_valid=False)
        rows, _, _ = self.extract([dict(candidate=1, correct=False, tokens=100, elapsed_s=20)],
                                 [transition], {'correct': True, 'code_sha256': 'seed', 'latency_us': 5})
        self.assertIsNone(rows[0]['best_search_latency_us'])


if __name__ == '__main__':
    unittest.main()
