"""CPU-only checks of trusted contract logic; no CUDA or model calls."""
import types
import hashlib
import json
import sys
from pathlib import Path
import unittest
from unittest.mock import patch
import torch
import evaluate as ev
from contracts import cases


class ContractChecks(unittest.TestCase):
    def test_public_shape_and_dtype_scope(self):
        self.assertEqual([len(cases(f)) for f in ['rms','silu','merge']], [8,10,10])
        self.assertEqual({c['dtype'] for c in cases('rms')}, {'fp32'})

    def test_missing_sgl_package_never_substitutes_baseline(self):
        with patch.dict(sys.modules, {'sgl_kernel':None}):
            with self.assertRaises(ModuleNotFoundError):
                ev.load_baseline('merge')

    def test_missing_sgl_api_never_substitutes_baseline(self):
        with patch.dict(sys.modules, {'sgl_kernel':types.ModuleType('sgl_kernel')}):
            with self.assertRaisesRegex(RuntimeError,'lacks required merge API'):
                ev.load_baseline('merge')

    def test_repaired_source_and_original_match_recorded_hashes(self):
        fixtures=Path(__file__).parent/'fixtures'
        record=json.loads((fixtures/'provenance.json').read_text())
        original=ev.ROOT/record['source']
        self.assertEqual(ev.digest(original),record['upstream_sha256'])
        self.assertEqual(ev.digest(fixtures/'rms_v1_sgl_contract.cu'),record['modified_sha256'])
        self.assertNotEqual(record['upstream_sha256'],record['modified_sha256'])

    def test_independent_gate_rows_are_heldout_extension(self):
        # Redirect tensor factories to CPU; never query or initialize CUDA.
        real_generator=torch.Generator; real_randn=torch.randn
        def generator(**kwargs):return real_generator(device='cpu')
        def randn(*args,**kwargs):
            kwargs['device']='cpu';return real_randn(*args,**kwargs)
        case={'family':'silu','dtype':'fp16','shape':[4,16]}
        with patch.object(torch,'Generator',side_effect=generator),patch.object(torch,'randn',side_effect=randn):
            public=ev.inputs_for(torch,case,123,'normal')[0][:,16:]
            heldout=ev.inputs_for(torch,case,123,'independent_rows')[0][:,16:]
        self.assertTrue(torch.equal(public[0],public[1]))
        self.assertFalse(torch.equal(heldout[0],heldout[1]))

    def test_merge_log2_and_value_average(self):
        case = {'family':'merge'}
        va = torch.tensor([[[1.,3.]]],dtype=torch.float16)
        vb = torch.tensor([[[5.,7.]]],dtype=torch.float16)
        sa = torch.zeros((1,1)); sb = torch.zeros_like(sa)
        v,s = ev.oracle(torch,case,[va,sa,vb,sb])
        self.assertTrue(torch.equal(v,torch.tensor([[[3.,5.]]],dtype=torch.float16)))
        self.assertTrue(torch.equal(s,torch.ones_like(sa)))

    def test_merge_common_score_shift(self):
        va=torch.tensor([[[1.,2.]]],dtype=torch.bfloat16);vb=-va
        sa=torch.tensor([[2.]]);sb=torch.tensor([[-3.]])
        a=ev.oracle(torch,{'family':'merge'},[va,sa,vb,sb])
        b=ev.oracle(torch,{'family':'merge'},[va,sa+80,vb,sb+80])
        self.assertTrue(torch.equal(a[0],b[0]))
        self.assertTrue(torch.allclose(a[1]+80,b[1]))

    def test_silu_uses_both_concat_halves(self):
        x=torch.tensor([[0.,1.,2.,3.]],dtype=torch.float16)
        y=ev.oracle(torch,{'family':'silu','shape':[1,2]},[x])[0]
        self.assertEqual(y.dtype,torch.float16)
        self.assertEqual(y[0,0],0)
        self.assertAlmostEqual(float(y[0,1]),2.193,places=2)

    def rms_check(self, candidate_updates_residual, contract):
        case={'family':'rms','dtype':'fp32','shape':[1,4]}
        inputs=[torch.tensor([[1.,2.,3.,4.]]),torch.ones(1,4),torch.ones(4)]
        def make_call(_torch,_case,original,fn,**kwargs):
            local=[x.clone() for x in original]
            def invoke():
                y,z=ev.oracle(torch,case,local)
                local[0].copy_(y)
                if fn=='baseline' or candidate_updates_residual:
                    local[1].copy_(z)
                return local[:2]
            return invoke,local
        with patch.object(ev,'prepare_call',side_effect=make_call),patch.object(torch.cuda,'synchronize'):
            return ev.validate_case(torch,case,inputs,'candidate','baseline',contract,'preallocated')

    def test_original_rms_public_output_passes_full_state_fails(self):
        d=self.rms_check(False,'sgl_full')
        self.assertTrue(d['public_correct'])
        self.assertTrue(d['public_fixture_state_correct'])
        self.assertFalse(d['strict_correct'])
        self.assertFalse(d['correct'])

    def test_repaired_rms_full_state_passes(self):
        d=self.rms_check(True,'sgl_full')
        self.assertTrue(d['strict_correct'])
        self.assertTrue(d['correct'])
        self.assertFalse(d['public_fixture_state_correct'])

    def test_rms_benchmark_resets_before_all_120_invocations(self):
        calls=[]; prepared=[]
        def prepare(*args,**kwargs):
            prepared.append(1)
            return lambda:calls.append(1),[]
        class Event:
            def __init__(self,**kwargs):pass
            def record(self):pass
            def elapsed_time(self,other):return .005
        fake=types.SimpleNamespace(cuda=types.SimpleNamespace(Event=Event,synchronize=lambda:None))
        with patch.object(ev,'prepare_call',side_effect=prepare):
            d=ev.benchmark(fake,{'family':'rms'},[],None)
        self.assertEqual(len(prepared),120)
        self.assertEqual(len(calls),120)
        self.assertEqual(len(d['samples_us']),100)
        self.assertEqual(d['mean_us'],5.)

    def test_nonfinite_output_rejected(self):
        d=ev.compare(torch,torch.tensor([float('nan')]),torch.tensor([0.]),1e-2,1e-2)
        self.assertFalse(d['ok'])
        self.assertIsNone(d['max_abs'])


if __name__=='__main__':
    unittest.main()
