#!/usr/bin/env python3
"""Report the separate Astra-aligned local pilot, never substitute prior results."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

PHASE = 'astra_development'
VARIANTS = ('astra_style', 'relay')
FAMILIES = ('rms', 'silu', 'merge')
COHORT_KEYS = ('model', 'provider', 'model_revision', 'quantization', 'protocol_hash',
               'controller_hash', 'evaluator_hash', 'task_manifest_hash', 'decoding',
               'contract', 'measurement_scope', 'final_measurement_protocol',
               'roles_adapter_sha256', 'contracts_hash', 'model_client_hash')
FAMILY_COHORT_KEYS = ('initial_code_sha256', 'task_contract_sha256')


def number(value):
    if isinstance(value, bool) or value is None:
        return None
    try:
        value = float(value)
    except (ValueError, TypeError):
        return None
    return value if math.isfinite(value) else None


def fmt(value, digits=3):
    value = number(value)
    return 'NA' if value is None else f'{value:.{digits}f}'


def case_ids(values):
    """Extract actual workload IDs without the source/target task-name prefix."""
    if values is None:
        return set()
    if not isinstance(values, list):
        raise ValueError('Case metadata must be a list of IDs or case objects')
    result = set()
    for value in values:
        identifier = value.get('case_id') if isinstance(value, dict) else value
        if not isinstance(identifier, str) or not identifier:
            raise ValueError('Case metadata requires nonempty case_id strings')
        result.add(identifier)
    return result


def load_runs(paths):
    files = {p.resolve() for root in paths for p in
             (root.rglob('result.json') if root.is_dir() else [root])}
    runs, excluded, identities, ids = [], {}, set(), set()
    for path in sorted(files):
        if path.name.endswith('.partial.json'):
            continue
        record = json.loads(path.read_text())
        if not isinstance(record, dict) or 'run_id' not in record:
            continue
        if record.get('variant') == 'source':
            excluded['source'] = excluded.get('source', 0) + 1
            continue
        if record.get('phase') != PHASE:
            phase = str(record.get('phase', 'missing'))
            excluded[phase] = excluded.get(phase, 0) + 1
            continue
        for key in ('variant', 'task_id', 'repeat', 'status', 'correct', 'reference_label'):
            if key not in record:
                raise ValueError(f'{path}: missing {key}')
        family = record.get('kernel', record.get('family'))
        if record['variant'] not in VARIANTS or family not in FAMILIES:
            raise ValueError(f'{path}: unknown family/variant')
        if not isinstance(record['correct'], bool):
            raise ValueError(f'{path}: correctness must be explicit')
        if record['status'] in {'running', 'initializing'}:
            continue
        if record.get('rounds_requested') != 5:
            raise ValueError(f'{path}: expected five requested rounds')
        completed = number(record.get('rounds_completed'))
        if completed is None or completed != int(completed) or not 0 <= completed <= 5:
            raise ValueError(f'{path}: invalid completed round count')
        identity = (family, record['variant'], record['repeat'])
        if identity in identities or record['run_id'] in ids:
            raise ValueError(f'{path}: duplicate run or family/variant/repeat')
        identities.add(identity); ids.add(record['run_id'])
        baseline = number(record.get('baseline_latency_us'))
        latency = number(record.get('optimized_latency_us', record.get('best_latency_us')))
        if any(value is not None and value <= 0 for value in (baseline, latency)):
            raise ValueError(f'{path}: timing must be positive')
        if record['correct'] and latency is None:
            raise ValueError(f'{path}: correct final result requires an independently measured latency')
        speedup = baseline / latency if record['correct'] and baseline and latency else None
        supplied = number(record.get('speedup'))
        if supplied is not None and (speedup is None or not math.isclose(speedup, supplied, rel_tol=1e-3)):
            raise ValueError(f'{path}: speedup disagrees with final paired latencies')
        runs.append({**record, 'kernel': family, 'baseline_latency_us': baseline,
                     'optimized_latency_us': latency if record['correct'] else None,
                     'speedup': speedup, '_source_file': str(path)})
    for key in COHORT_KEYS:
        values = {json.dumps(r[key], sort_keys=True) for r in runs if key in r}
        if len(values) > 1:
            raise ValueError(f'Mixed {key}; report distinct cohorts separately')
    targets = {r['task_id'] for r in runs}
    target_cases = set().union(*(case_ids(r.get('cases')) for r in runs))
    for run in runs:
        if targets & set(run.get('source_task_ids', [])):
            raise ValueError(f'{run["run_id"]}: source/target task leakage')
        historical_cases = case_ids(run.get('source_case_ids')) | case_ids(run.get('source_cases'))
        if target_cases & historical_cases:
            raise ValueError(f'{run["run_id"]}: source/target workload case leakage')
    for family in FAMILIES:
        family_runs = [r for r in runs if r['kernel'] == family]
        for key in FAMILY_COHORT_KEYS:
            values = {json.dumps(r[key],sort_keys=True) for r in family_runs if key in r}
            if len(values) > 1:
                raise ValueError(f'{family}: mixed {key}; arms must share the same qualified seed and task contract')
        if len({r['task_id'] for r in family_runs}) > 1:
            raise ValueError(f'{family}: arms have different target tasks')
        actual_cases = {json.dumps(sorted(case_ids(r['cases']))) for r in family_runs if 'cases' in r}
        if len(actual_cases) > 1:
            raise ValueError(f'{family}: arms have different actual target case IDs')
        if len({r['reference_label'] for r in family_runs}) > 1:
            raise ValueError(f'{family}: arms have different runtime references')
    return runs, excluded


def write_report(runs, excluded, output, expected_repeats=1):
    output.mkdir(parents=True, exist_ok=True)
    planned = len(FAMILIES) * len(VARIANTS) * expected_repeats
    lines = ['# Astra-aligned local Qwen pilot', '',
             f'Completed target runs: **{len(runs)}/{planned}**. Five requested optimization rounds per run.', '',
             'This is an adapted local-Qwen/A6000 prototype, not an exact reproduction of Astra\'s o4-mini/H100 results. Both methods use Astra-style specialization and the same qualified v1 seed. Relay receives source-only best code as context for a first-round adaptation, which consumes a generated-candidate round. The comparison jointly changes code-reuse context and source experience; it does not isolate experience or multi-agent collaboration.', '',
             'Retrieval uses contract/code features and actual source outcomes. No NCU counters are collected, so the current hardware bottleneck remains unknown; this is not a test of the full proposed bottleneck-guided Retrieval 2 mechanism.', '',
             'The trusted correctness suite is fixed across arms. RMS requires both in-place input and residual outputs; SiLU uses FP16 concatenated input and includes independent-row-gate held-out validation; merge uses FP16 values, FP32 log2 scores, and preallocated outputs on both sides.', '',
             'Final latency is the median of three paired repetitions\' per-repetition means (20 warmups and 100 CUDA-event samples per repetition). Speedup is reference latency / selected-kernel latency. It measures the declared full extension/API call scope, not end-to-end serving. Qualification establishes the exact pinned SGL reference; the reference name remains explicit.', '',
             'One run per condition does not estimate run-to-run uncertainty. Failed completed runs remain visible. Missing/unqualified measurements are NA, never zero. Tokens and elapsed costs are retained only as secondary raw accounting in `runs.json`.', '']
    if not runs:
        lines += ['**No target experiment has completed. This table contains planned conditions, not measured results.**', '']
    lines += ['| Kernel | Method | Repeat | Rounds completed/requested | Status | Correct | Reference | Baseline µs | Selected µs | Speedup |',
              '|---|---|---:|---:|---|---|---|---:|---:|---:|']
    table = []
    for family in FAMILIES:
        for variant in VARIANTS:
            for repeat in range(expected_repeats):
                run = next((r for r in runs if r['kernel'] == family and r['variant'] == variant and r['repeat'] == repeat), None)
                if run is None:
                    row = dict(kernel=family,variant=variant,repeat=repeat,rounds_completed=None,
                               rounds_requested=5,status='unrun',correct=None,reference_label='unqualified',
                               baseline_latency_us=None,optimized_latency_us=None,speedup=None)
                else:
                    row = {key: run.get(key) for key in ('kernel','variant','repeat','rounds_completed',
                           'rounds_requested','status','correct','reference_label','baseline_latency_us',
                           'optimized_latency_us','speedup')}
                table.append(row)
                correct = 'NA' if row['correct'] is None else ('pass' if row['correct'] else 'fail')
                lines.append(f'| {family} | {variant} | {repeat} | {fmt(row["rounds_completed"],0)}/5 | {row["status"]} | {correct} | {row["reference_label"]} | {fmt(row["baseline_latency_us"])} | {fmt(row["optimized_latency_us"])} | {fmt(row["speedup"])} |')
    missing = {key: sum(r.get(key) is None for r in runs) for key in COHORT_KEYS + FAMILY_COHORT_KEYS}
    missing = {key: count for key, count in missing.items() if count}
    if missing:
        lines += ['', 'Metadata omissions (comparability not verified): ' + ', '.join(f'{k}: {v} runs' for k,v in missing.items()) + '.']
    lines += ['', 'History is newly constructed on three source-only shapes before target search. The earlier 12-record FP32 standalone bank, the offline 85-record extension, and released `*_ultimate.cu` artifacts are excluded from retrieval. Source construction is separate work and must not be described as free.', '',
              'The initial qualified implementation can be retained if no generated candidate improves it. Correctness of the returned kernel therefore does not imply successful optimization. Search diagnostics and independent final measurements are separate records.', '',
              'Source records and qualification records are excluded from this target table. Excluded run records by phase: ' + json.dumps(excluded, sort_keys=True) + '.', '',
              f'See [protocol.md]({Path(__file__).resolve().with_name("protocol.md")}) for the design and qualification requirements. Input hashes are in `report_manifest.json`.', '']
    (output/'results.md').write_text('\n'.join(lines))
    (output/'runs.json').write_text(json.dumps(runs, indent=2, allow_nan=False)+'\n')
    with (output/'results.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0])); writer.writeheader(); writer.writerows(table)
    manifest = {'phase':PHASE, 'unique_runs':len(runs), 'planned_runs':planned,
                'reporter_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'inputs':[{'path':r['_source_file'],'sha256':hashlib.sha256(Path(r['_source_file']).read_bytes()).hexdigest()} for r in runs]}
    (output/'report_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs',nargs='+',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--expected-repeats',type=int,default=1)
    args = parser.parse_args()
    if args.expected_repeats < 1:
        parser.error('expected repeats must be positive')
    runs, excluded = load_runs(args.inputs)
    if any(not 0 <= r['repeat'] < args.expected_repeats for r in runs):
        parser.error('observed repeat outside requested reporting range')
    write_report(runs,excluded,args.output,args.expected_repeats)
    print(f'Included {len(runs)} completed target runs; report: {args.output/"results.md"}')


if __name__ == '__main__':
    main()
