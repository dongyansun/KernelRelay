"""Report real candidate pass counts and final independent timings only."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('results', type=Path)
p.add_argument('--output', type=Path, required=True)
a = p.parse_args()
a.output.mkdir(parents=True, exist_ok=True)
rows = []
for family in ['rms', 'silu', 'merge']:
    folder = a.results/family
    if not (folder/'summary.json').exists():
        rows.append({'family': family, 'status': 'not_completed'})
        continue
    summary = json.loads((folder/'summary.json').read_text())
    final = summary.get('final') or {}
    reports = {r['code_sha256']: r for path in (folder/'evaluations').glob('*/result.json')
               for r in [json.loads(path.read_text())]}
    passed = 0
    attempted = summary['generated_candidates']
    for candidate in folder.glob('candidate_*.cu'):
        key = hashlib.sha256(candidate.read_bytes()).hexdigest()
        passed += bool(reports.get(key, {}).get('correct'))
    latency = final.get('latency_us')
    baseline = final.get('baseline_latency_us')
    selected = folder/'selected.cu'
    selected_hash = hashlib.sha256(selected.read_bytes()).hexdigest() if selected.exists() else None
    row = dict(family=family, status=summary['status'], new_correct=passed,
               generated=attempted, final_correct=final.get('correct', False),
               latency_us=latency, baseline_us=baseline,
               speedup=baseline/latency if baseline and latency else None,
               retained_seed=selected_hash == summary['task']['sha256'],
               model_calls=summary['model_calls'])
    rows.append(row)
keys = list(dict.fromkeys(k for row in rows for k in row))
with (a.output/'results.csv').open('w') as f:
    writer = csv.DictWriter(f, fieldnames=keys)
    writer.writeheader()
    writer.writerows(rows)
(a.output/'results.json').write_text(json.dumps(rows, indent=2)+'\n')
lines = ['# KernelBlaster local Qwen matched-task pilot', '',
    'Official RLNCUAgent with documented local-model and Torch-extension adapters. '
    'Single rollout / up to five generated attempts per task; not the default full search. '
    'Final timing is independent and unprofiled, in microseconds. Seed fallback is reported separately.', '',
    '| Task | New correct / generated | Final correct | Kernel us | SGL us | Speedup | Seed retained |',
    '|---|---:|---|---:|---:|---:|---|']
for r in rows:
    if 'generated' not in r:
        lines.append(f"| {r['family']} | pending | — | — | — | — | — |")
        continue
    def fmt(v):
        return f'{v:.3f}' if v is not None else '—'
    lines.append(f"| {r['family']} | {r['new_correct']}/{r['generated']} | {r['final_correct']} | {fmt(r['latency_us'])} | {fmt(r['baseline_us'])} | {fmt(r['speedup'])} | {r['retained_seed']} |")
lines += ['', 'Comparisons with the earlier Astra-style/Relay pilot are exploratory: '
          'same tasks, initial sources, model and evaluation contract, but different '
          'search feedback, prompts, model-call counts and measurement session. '
          'No statistically reliable superiority claim follows from one run.']
(a.output/'SUMMARY.md').write_text('\n'.join(lines)+'\n')
print(json.dumps(rows, indent=2))
