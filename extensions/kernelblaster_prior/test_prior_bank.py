import copy
import json
import unittest
from prior_bank import (SOURCE_FILE, MEASURED_FILE, STUDY, COMMIT, UPSTREAM_PATH,
                        convert_priors, combine_records, NextVersionBank, format_evidence, file_sha)
from memory import ExperienceBank


class PriorBankTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = json.loads(SOURCE_FILE.read_text())
        cls.measured = json.loads(MEASURED_FILE.read_text())
        cls.source_sha = file_sha(SOURCE_FILE)
        cls.priors = convert_priors(cls.source, cls.source_sha)
        cls.records = combine_records(cls.measured, cls.priors)
        cls.task = {'task_id': 'heldout_audit', 'family': 'rms', 'language': 'cuda',
                    'dtype': 'float32', 'gpu_arch': 'sm_86', 'features': ['reduction', 'residual_write']}

    def test_lossless_conversion_and_exact_provenance(self):
        self.assertEqual(len(self.priors), 73)
        self.assertEqual(len(self.records), 85)
        for record in self.priors:
            p = record['provenance']
            original = self.source['optimization_strategies'][p['group']]['optimizations'][p['entry_index']]
            self.assertEqual(record['upstream_entry_unmodified'], original)
            self.assertEqual(p['commit'], COMMIT)
            self.assertEqual(p['path'], UPSTREAM_PATH)
            self.assertEqual(p['file_sha256'], self.source_sha)
            self.assertEqual(p['technique'], original['technique'])
            self.assertTrue(all(value is None for value in record['measured'].values()))
            self.assertIsNone(record['family'])
            self.assertEqual(record['requirements'], {})
            self.assertEqual(record['applicability']['source_conditions'][2]['text'], original['description'])

    def test_existing_measurements_and_failures_are_not_relabelled(self):
        self.assertEqual(self.records[:12], self.measured)
        self.assertEqual([r['experience_id'] for r in self.records[:12]], [r['experience_id'] for r in self.measured])
        self.assertTrue(any(r['measured']['correct'] is False for r in self.records[:12]))
        self.assertTrue(any(r['measured']['before_latency_us'] is None for r in self.records[:12]))

    def test_reject_source_with_actual_results_instead_of_erasing_them(self):
        source = copy.deepcopy(self.source)
        source['optimization_strategies']['high_level_inefficiency']['optimizations'][0]['actual_speedup'] = 1.2
        with self.assertRaises(ValueError):
            convert_priors(source, 'test')

    def test_v1_scores_preserved_and_no_false_measured_prior_bonus(self):
        query = {'bottleneck': 'memory_bound', 'features': self.task['features']}
        first = ExperienceBank(self.measured).retrieve(self.task, query)
        second = NextVersionBank(self.records).retrieve(self.task, query)
        for rid, old in first['scores'].items():
            self.assertEqual(old['components'], second['scores'][rid]['components'])
            self.assertEqual(old['total'], second['scores'][rid]['total'])
        self.assertEqual(len(second['eligible_ids']), 79)
        for record in self.priors:
            components = second['scores'][record['experience_id']]['components']
            self.assertEqual(components['family'], 0)
            self.assertEqual(components['features'], 0)
            self.assertEqual(components['measured_gain'], 0)

    def test_none_random_and_isolation(self):
        bank = NextVersionBank(self.records)
        returned = bank.records
        returned[0]['measured']['correct'] = 'corrupted'
        self.assertEqual(bank.records[0], self.records[0])
        self.assertEqual(bank.retrieve(self.task, mode='none')['records'], [])
        one = bank.retrieve(self.task, mode='random', seed=42)
        two = bank.retrieve(self.task, mode='random', seed=42)
        self.assertEqual(one['records'], two['records'])
        leaked_task = {**self.task, 'task_id': self.measured[0]['source_task_id']}
        result = bank.retrieve(leaked_task)
        self.assertNotIn(self.measured[0]['experience_id'], result['eligible_ids'])

    def test_priors_can_be_selected_without_a_forced_quota(self):
        task = {**self.task, 'family': 'silu', 'features': ['activation', 'elementwise']}
        result = NextVersionBank(self.records).retrieve(task, {'bottleneck': 'low_utilization'})
        self.assertEqual([r['evidence_kind'] for r in result['records']], ['measured', 'expert_prior'])

    def test_prompt_preserves_nulls_and_evidence_kind_without_dropping_records(self):
        chosen = [self.priors[0], self.measured[0]]
        text, ids = format_evidence(chosen)
        packed = json.loads(text)
        self.assertEqual(ids, [r['experience_id'] for r in chosen])
        self.assertEqual(packed[0]['evidence_kind'], 'expert_prior')
        self.assertTrue(all(value is None for value in packed[0]['measured'].values()))
        self.assertEqual(packed[1]['measured'], self.measured[0]['measured'])
        self.assertIn('UNMEASURED', packed[0]['evidence_notice'])
        with self.assertRaises(ValueError):
            format_evidence(chosen, max_chars=10)

    def test_active_bank_matches_freeze_after_read_only_operations(self):
        freeze = json.loads((STUDY / 'freeze.json').read_text())
        before = file_sha(MEASURED_FILE)
        NextVersionBank(self.records).retrieve(self.task)
        format_evidence([self.priors[0]])
        self.assertEqual(file_sha(MEASURED_FILE), before)
        self.assertEqual(before, freeze['experience_bank_sha256'])


if __name__ == '__main__':
    unittest.main()
