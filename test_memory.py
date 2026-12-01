"""Meaningful isolation, applicability, and prompt-contract checks."""
import unittest
from memory import ExperienceBank, ImplementationBank, record_transition, state_profile, OptimizationEntry, optimization_entry
from roles import build_prompt, format_experiences

class MemoryTests(unittest.TestCase):
    def setUp(self):
        self.task = {'task_id': 'target1', 'family': 'rmsnorm', 'dtype': 'float32', 'layout': 'contiguous', 'width': 1024,
                     'language': 'cuda', 'features': ['reduction'], 'gpu_arch': 'sm86'}
        self.records = []
        for i,(family,bottleneck) in enumerate([('rmsnorm','memory_bound'),('silu','compute_bound'),('rmsnorm','latency_bound')]):
            t=dict(self.task,task_id=f'source{i}',family=family)
            r=record_transition(t, {'code':'old\n','latency_us':4.0}, {'code':f'new{i}\n','latency_us':3.0,'correct':True},
                                action=f'action{i}',diagnosis={'bottleneck':bottleneck},requirements={'dtype':'float32'})
            self.records.append(r)

    def test_frozen_and_no_target_leakage(self):
        records=self.records+[{**self.records[0],'experience_id':'leak','source_task_id':'target1'}]
        bank=ExperienceBank(records)
        before=bank.bank_hash
        records[0]['action']='tampered'
        out=bank.retrieve(self.task,{'bottleneck':'memory_bound'},k=1)
        self.assertEqual(out['records'][0]['action'],'action0')
        self.assertIn('leak',out['rejected'])
        out['records'][0]['action']='mutated return'
        self.assertEqual(bank.records[0]['action'],'action0')
        self.assertEqual(before,bank.bank_hash)

    def test_same_pool_random_and_matched(self):
        bank=ExperienceBank(self.records)
        m=bank.retrieve(self.task,{'bottleneck':'compute_bound'},k=1)
        r=bank.retrieve(self.task,{'bottleneck':'compute_bound'},mode='random',k=1,seed=41)
        self.assertEqual(m['eligible_ids'],r['eligible_ids'])
        self.assertEqual(len(m['records']),len(r['records']))
        self.assertEqual(r,bank.retrieve(self.task,{'bottleneck':'compute_bound'},mode='random',k=1,seed=41))
        self.assertEqual(m['records'][0]['action'],'action1')
        self.assertTrue(m['ranking_identifiable'])
        self.assertEqual(bank.retrieve(self.task,mode='none')['records'],[])

    def test_hard_requirements(self):
        r={**self.records[0],'requirements':{'width_multiple':32,'allow_fast_math':True}}
        bank=ExperienceBank([r])
        self.assertFalse(bank.retrieve(self.task)['records'])
        self.assertTrue(bank.retrieve(dict(self.task,allow_fast_math=True))['records'])
        self.assertFalse(bank.retrieve(dict(self.task,width=1025,allow_fast_math=True))['records'])

    def test_upstream_schema_and_unknown(self):
        e=optimization_entry(self.records[0])
        self.assertIsInstance(e,OptimizationEntry)
        self.assertAlmostEqual(e.actual_speedup,4/3)
        self.assertIsNone(e.predicted_improvement)
        self.assertEqual(state_profile({}).primary_bottleneck,'unknown')

    def test_source_retrieval(self):
        bank=ImplementationBank([{'implementation_id':'a','source_task_id':'s','family':'rmsnorm'},
                                 {'implementation_id':'b','source_task_id':'z','family':'silu'}])
        self.assertEqual(bank.retrieve(self.task,k=1)['records'][0]['implementation_id'],'a')

    def test_context_packing_preserves_record_count_and_measurement(self):
        records=[{**r,'code_diff':'x'*15000} for r in self.records]
        text,ids=format_experiences(records,max_chars=5000)
        import json
        payload=json.loads(text)
        self.assertEqual(len(payload),len(records))
        self.assertEqual(payload[0]['measured'],records[0]['measured'])
        self.assertTrue(payload[0]['code_diff_truncated'])
        self.assertLessEqual(len(text),5000)

    def test_roles_have_contract_and_no_private_cases(self):
        task=dict(self.task,heldout_inputs='SECRET_CASES')
        for role in ['planner','coder','tester','profiler','single']:
            p=build_prompt(role,task,'__global__ void kernel() {}',experiences=self.records)
            self.assertNotIn('SECRET_CASES',p)
            self.assertIn('target1',p)
            self.assertIn('Return JSON',p)
        self.assertNotIn('PyBind11 export function',build_prompt('coder',task))

if __name__=='__main__':unittest.main()
