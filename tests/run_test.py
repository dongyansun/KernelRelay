"""Controller integrity tests with labelled synthetic test doubles only.

No GPU, inference, or experiment result generation occurs in these tests.
"""
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
SPEC=importlib.util.spec_from_file_location('kernelrelay_run_under_test',ROOT/'run.py')
runner=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(runner)


class FakeModel:
    stop_tester=False
    def __init__(self,*args,**kwargs):
        self.calls=0;self.total_tokens=0;self.tokens_complete=True;self.usage_complete=True
    def call(self,prompt,role='single',seed=None):
        self.calls+=1;self.total_tokens+=10
        if role=='tester' and self.stop_tester:raise StopIteration('synthetic tester budget boundary')
        values={
          'profiler':{'bottleneck':'unknown'},
          'planner':{'action':'synthetic_edit','plan':'test only'},
          'coder':{'action':'synthetic_edit','code':'SYNTHETIC_CANDIDATE_A','change_summary':'test only'},
          'single':{'action':'synthetic_edit','code':'SYNTHETIC_CANDIDATE_A','plan':'test only'},
          'tester':{'assessment':'test double'},
        }
        return {'text':json.dumps(values[role]),'tokens':10,'elapsed_s':0.01}


class FakeEvaluator:
    fail_candidate_heldout=False
    candidate_final_latency=5.0
    def __init__(self,*args,**kwargs):pass
    def evaluate(self,task,code,label,phase='search',profile=False):
        candidate=code=='SYNTHETIC_CANDIDATE_A'
        if phase=='heldout' and candidate and self.fail_candidate_heldout:
            return {'correct':False,'status':'incorrect','error':'synthetic heldout failure'}
        latency=(self.candidate_final_latency if phase=='heldout' else 5.0) if candidate else 10.0
        return {'correct':True,'status':'valid','latency_us':latency,'profile':{'available':False,'kernels':[]}}
    def evaluate_pair(self,task,parent_code,child_code,label,phase='search',repeats=3):
        p=self.evaluate(task,parent_code,label+'-parent',phase)
        c=self.evaluate(task,child_code,label+'-child',phase)
        return {'correct':p['correct'] and c['correct'],'parent_latency_us':p.get('latency_us'),
                'child_latency_us':c.get('latency_us'),'speedup':p.get('latency_us',1)/c.get('latency_us',1),
                'runs':{'parent':[p],'child':[c]}}


class RunIntegrityTest(unittest.TestCase):
    def setUp(self):
        FakeModel.stop_tester=False
        FakeEvaluator.fail_candidate_heldout=False
        FakeEvaluator.candidate_final_latency=5.0

    def run_fixture(self,variant='M1',candidates=1):
        with tempfile.TemporaryDirectory(prefix='kernelrelay-test-only-') as d:
            a=runner.parser().parse_args(['--task','rms_shape','--variant',variant,'--output',d,
                '--phase','development','--start','shared','--candidates',str(candidates),
                '--tokens','10000','--seconds','600','--target-speedup','1.1'])
            with patch.object(runner,'ModelClient',FakeModel),patch.object(runner,'Evaluator',FakeEvaluator):
                return runner.run(a)

    def test_measured_improvement_survives_tester_stop(self):
        FakeModel.stop_tester=True
        result=self.run_fixture(candidates=2)
        self.assertTrue(result['correct'])
        self.assertEqual(result['best_latency_us'],5.0)
        self.assertEqual(result['candidate_attempts'],1)
        self.assertTrue(result['target_reached'])

    def test_heldout_failure_uses_valid_seed_fallback(self):
        FakeEvaluator.fail_candidate_heldout=True
        result=self.run_fixture()
        self.assertTrue(result['correct'])
        self.assertEqual(result['best_latency_us'],10.0)
        self.assertFalse(result['target_reached'])

    def test_final_slowdown_reconciles_target_event(self):
        FakeEvaluator.candidate_final_latency=9.9
        result=self.run_fixture()
        self.assertTrue(result['correct'])
        self.assertLess(result['speedup'],result['target_speedup'])
        self.assertFalse(result['target_reached'])
        self.assertIsNone(result['tokens_to_target'])
        self.assertIsNone(result['time_to_target_s'])
        self.assertIsNone(result['attempts_to_target'])


if __name__=='__main__':unittest.main()
