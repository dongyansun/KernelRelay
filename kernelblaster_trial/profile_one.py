"""Profile only the candidate invocation, retaining the existing task interface."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'astra_trial/evaluation'))
import evaluate as ev
import torch

p = argparse.ArgumentParser()
p.add_argument('--family', required=True)
p.add_argument('--source', required=True)
p.add_argument('--case', required=True)
p.add_argument('--output', required=True)
a = p.parse_args()
out = Path(a.output)
out.mkdir(parents=True, exist_ok=True)
case = next(c for c in ev.cases(a.family) if c['case_id'] == a.case)
module, _ = ev.load_candidate(a.source, out, torch)
inputs = ev.inputs_for(torch, case, 123)
invoke, _ = ev.prepare_call(torch, case, inputs, getattr(module, ev.EXPORTS[a.family]), merge_outputs='preallocated')
for _ in range(20):
    invoke()
torch.cuda.synchronize()
torch.cuda.cudart().cudaProfilerStart()
invoke()
torch.cuda.synchronize()
torch.cuda.cudart().cudaProfilerStop()
