"""Unit tests use synthetic fixtures only; no fixture is an experiment result."""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

SPEC=importlib.util.spec_from_file_location('kernelrelay_report',Path(__file__).resolve().parents[1]/'report.py')
report=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(report)


def fixture(run_id='r1', **overrides):
    row=dict(run_id=run_id,experiment=['E2','E3'],variant='M1',task_id='test_task',repeat=0,
             phase='confirmatory',status='completed',correct=True,baseline_latency_us=10,
             best_latency_us=5,speedup=2,tokens=100,elapsed_s=20,candidate_attempts=4,
             compile_attempts=4,target_speedup=1.5,target_reached=True,tokens_to_target=80,
             time_to_target_s=15,attempts_to_target=3,valid_faster_edits=2,
             repeated_ineffective_edits=1,model='fixture-model',seed_hash='same-seed')
    row.update(overrides);return row


class ReportTest(unittest.TestCase):
    def load(self, rows):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'input.json';p.write_text(json.dumps(rows))
            return report.load_runs([p])

    def test_excludes_development_and_shares_observation(self):
        runs,excluded=self.load([fixture(),fixture('dev',phase='development')])
        self.assertEqual(len(runs),1);self.assertEqual(excluded,{'development':1})
        self.assertEqual(report.parse_experiments(runs[0]['experiment']),['E2','E3'])

    def test_partial_snapshot_is_not_duplicate_run(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            (root/'result.json').write_text(json.dumps(fixture()))
            (root/'result.partial.json').write_text(json.dumps(fixture(status='running')))
            runs,_=report.load_runs([root])
            self.assertEqual(len(runs),1)

    def test_failure_remains_in_denominator(self):
        runs,_=self.load([fixture(),fixture('r2',repeat=1,correct=False,status='compile_failed',
                        target_reached=False,best_latency_us=None,speedup=None,
                        tokens_to_target=None,time_to_target_s=None,attempts_to_target=None,
                        valid_faster_edits=0)])
        result=report.summarize(runs,'E2','M1',12)
        self.assertEqual(result['correctness_rate'],.5)
        self.assertEqual(result['target_attainment_rate'],.5)
        self.assertEqual(result['geomean_speedup_valid_only'],2)
        self.assertEqual(result['correct_and_faster_edit_rate'],.25)
        self.assertEqual(result['median_tokens_to_target_attained_only'],80)

    def test_incomplete_usage_is_not_reported_as_full_cost(self):
        runs,_=self.load([fixture(tokens_complete=False)])
        row=report.summarize(runs,'E2','M1',12)
        self.assertIsNone(row['mean_tokens_all_runs'])
        self.assertIsNone(row['median_tokens_to_target_attained_only'])

    def test_no_target_is_not_zero_cost(self):
        runs,_=self.load([fixture(target_reached=False,speedup=1,best_latency_us=10,
                                 tokens_to_target=None,time_to_target_s=None,attempts_to_target=None)])
        row=report.summarize(runs,'E2','M1',12)
        self.assertIsNone(row['median_tokens_to_target_attained_only'])
        self.assertEqual(row['target_attainment_rate'],0)

    def test_reject_duplicate_and_incompatible_models(self):
        with self.assertRaises(ValueError):self.load([fixture(),fixture()])
        with self.assertRaises(ValueError):self.load([fixture(),fixture('r2',repeat=1,model='different')])

    def test_reject_invalid_metric(self):
        with self.assertRaises(ValueError):self.load([fixture(speedup=20)])
        with self.assertRaises(ValueError):self.load([fixture(valid_faster_edits=10)])

    def test_reject_controller_or_task_manifest_mix(self):
        for key in ('controller_hash','task_manifest_hash'):
            with self.assertRaises(ValueError):
                self.load([fixture(**{key:'a'}),fixture('r2',repeat=1,**{key:'b'})])

    def test_decoding_allows_independent_repeat_seeds(self):
        rows=[fixture(decoding={'temperature':.6,'seed_base':0}),
              fixture('r2',repeat=1,decoding={'temperature':.6,'seed_base':1000})]
        runs,_=self.load(rows)
        self.assertEqual(len(runs),2)
        with self.assertRaises(ValueError):
            self.load([fixture(decoding={'temperature':.6}),fixture('r2',repeat=1,decoding={'temperature':.9})])

    def test_reject_wrong_start_mode(self):
        with self.assertRaises(ValueError):self.load([fixture(start_mode='full')])

    def test_source_costs_include_failed_runs_without_target_rows(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            source1=fixture('source1',phase='source',variant='source',experiment=['source'],protocol_hash='a')
            source2=fixture('source2',phase='source',variant='source',experiment=['source'],protocol_hash='b',
                            status='no_valid_candidate',correct=False,target_reached=False,tokens=50)
            for record in (source1,source2):
                path=root/record['run_id'];path.mkdir();(path/'result.json').write_text(json.dumps(record))
            (root/'manifest.json').write_text(json.dumps({'stage':'bank','jobs':[{'run_id':x} for x in ('source1','source2')]}))
            bank=root/'experience_bank.json';bank.write_text(json.dumps([{'source_task_id':'test_task'}]))
            costs=report.summarize_bank([root],bank)
            self.assertEqual(costs['observed_source_runs'],2)
            self.assertTrue(costs['source_coverage_complete'])
            self.assertEqual(costs['tokens'],150)
            self.assertEqual(costs['aggregate_elapsed_s'],40)
            self.assertEqual(costs['bank_records'],1)
            self.assertEqual(costs['source_protocol_hashes'],['a','b'])
            target_runs,excluded=report.load_runs([root],{'development'})
            self.assertEqual(target_runs,[])
            self.assertEqual(excluded,{'source':2})

    def test_incomplete_bank_is_subtotal(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            row=fixture('source1',phase='source',variant='source',experiment=['source'],tokens=None,tokens_complete=False,known_tokens=25)
            (root/'result.json').write_text(json.dumps(row))
            (root/'manifest.json').write_text(json.dumps({'stage':'bank','jobs':[{'run_id':'source1'},{'run_id':'source2'}]}))
            costs=report.summarize_bank([root])
            self.assertFalse(costs['source_coverage_complete'])
            self.assertIsNone(costs['tokens'])
            self.assertEqual(costs['known_token_subtotal'],25)
            self.assertEqual(costs['missing_source_run_ids'],['source2'])

    def test_development_report_is_clearly_labelled(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);source=root/'input.json'
            source.write_text(json.dumps(fixture(phase='development')))
            runs,excluded=report.load_runs([source],{'development'})
            report.write_report(runs,excluded,root/'report',4,1,{'development'})
            text=(root/'report/results.md').read_text()
            self.assertIn('development pilot results',text)
            self.assertIn('not the formal paper experiments',text)
            self.assertIn('One run per task',text)
            chinese=(root/'report/SUMMARY.md').read_text()
            self.assertIn('实验 1',chinese)
            self.assertIn('实验 2',chinese)
            self.assertIn('实验 3',chinese)
            self.assertIn('不能直接据此排名',chinese)

    def test_setup_interruption_remains_separate_and_hashed(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);attempt=root/'setup';attempt.mkdir()
            record={'setup_attempt_id':'setup-0','status':'pre_search_setup_interruption',
                    'model_calls':0,'model_tokens':0,'original_intended_run_id':'r0',
                    'replacement_run_id':'r1','reason':'copy timeout'}
            (attempt/'interruption.json').write_text(json.dumps(record))
            (root/'execution_replacements.json').write_text(json.dumps({'r0':'r1'}))
            data=report.load_interruptions([root])
            self.assertEqual(len(data['records']),1)
            self.assertEqual(len(data['source_files']),2)
            (root/'result.json').write_text(json.dumps(fixture(phase='development')))
            runs,excluded=report.load_runs([root],{'development'})
            self.assertEqual(len(runs),1)
            report.write_report(runs,excluded,root/'out',4,1,{'development'},interruptions=data)
            self.assertIn('Setup interruptions outside agent search',(root/'out/results.md').read_text())
            manifest=json.loads((root/'out/report_manifest.json').read_text())
            self.assertEqual(len(manifest['inputs']),3)
            record['model_tokens']=100
            (attempt/'interruption.json').write_text(json.dumps(record))
            with self.assertRaises(ValueError):report.load_interruptions([root])

    def test_offline_bank_cannot_be_claimed_unused_if_target_hash_matches(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'manifest.json'
            path.write_text(json.dumps({'status':'isolated_next_version_offline_only',
                                        'connected_to_live_controller':False,'bank_canonical_sha256':'next'}))
            data=report.load_offline_extension(path,[fixture(bank_hash='old')])
            self.assertEqual(data['bank_canonical_sha256'],'next')
            with self.assertRaises(ValueError):
                report.load_offline_extension(path,[fixture(bank_hash='next')])

    def test_target_and_edit_cutoff_are_derived_and_explained(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            (root/'result.json').write_text(json.dumps(fixture(phase='development',target_speedup=1.1)))
            (root/'config.json').write_text(json.dumps({'improvement_threshold':.02}))
            runs,excluded=report.load_runs([root],{'development'})
            report.write_report(runs,excluded,root/'out',4,1,{'development'})
            english=(root/'out/results.md').read_text()
            chinese=(root/'out/SUMMARY.md').read_text()
            self.assertIn('1.10× speedup',english)
            self.assertIn('greater than **2%**',english)
            self.assertIn('target-contract-compatible standalone CUDA baseline',english)
            self.assertIn('不是统计显著性标准',chinese)

    def test_empty_report_is_explicit(self):
        with tempfile.TemporaryDirectory() as d:
            report.write_report([],{},Path(d),4,3,report.PHASES)
            text=(Path(d)/'results.md').read_text()
            self.assertIn('No eligible agent experiment results',text)
            self.assertIn('NA',text)


if __name__=='__main__':unittest.main()
