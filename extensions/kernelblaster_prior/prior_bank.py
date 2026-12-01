"""Offline-only KernelBlaster prior adapter; never changes the pilot bank.

Released strategy text is from NVlabs/KernelBlaster (Apache-2.0), pinned at
84237f91a391971e566cd9066bfb7e9514e957ee. The conversion, coarse state mapping,
and retrieval policy here are KernelRelay additions, not upstream reproduction.
"""
from __future__ import annotations
import copy
import hashlib
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from memory import canonical_hash, compatibility

COMMIT = '84237f91a391971e566cd9066bfb7e9514e957ee'
UPSTREAM_PATH = 'data/kernelblaster/optimization_database.json'
UPSTREAM_REPOSITORY = 'https://github.com/NVlabs/KernelBlaster'
SOURCE_FILE = ROOT / 'vendor/KernelBlaster' / UPSTREAM_PATH
MEASURED_FILE = ROOT / 'results/qwen-source-bank-dev01/experience_bank.json'
STUDY = ROOT / 'results/qwen-pilot-20261105'

# These are coarse retrieval suggestions, not evidence that a fine-grained
# state (bank conflicts, register pressure, etc.) was diagnosed on the target.
# No match is awarded for unknown. Unmapped groups remain available at score 0.
STATE_MAP = {
    'high_level_inefficiency': [],
    'memory_bandwidth_saturated': ['memory_bound'],
    'memory_latency_bound': ['memory_bound'],
    'memory_bank_conflicts': ['memory_bound'],
    'cache_inefficient': ['memory_bound'],
    'compute_throughput_saturated': ['compute_bound'],
    'instruction_mix_suboptimal': ['compute_bound'],
    'thread_divergence_high': ['low_utilization'],
    'low_occupancy_register_pressure': ['low_utilization'],
    'low_occupancy_shared_memory': ['low_utilization'],
    'insufficient_parallelism': ['low_utilization'],
    'hybrid_bound': ['memory_bound', 'compute_bound'],
    'memory_compute_balanced': ['memory_bound', 'compute_bound'],
    'latency_memory_bound': ['memory_bound', 'low_utilization'],
    'api_overhead_dominant': ['low_utilization'],
    # The pilot profiles device kernels, not PCIe/host-device transfer costs.
    'transfer_bandwidth_limited': [],
}
MEASUREMENT_FIELDS = ('correct', 'before_latency_us', 'after_latency_us',
                      'actual_improvement', 'actual_speedup',
                      'initial_elapsed_cycles', 'parent_report', 'child_report')


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def convert_priors(document, source_sha256):
    """Convert every released entry without inventing applicability or results."""
    strategies = document['optimization_strategies']
    if set(strategies) != set(STATE_MAP):
        raise ValueError('Source strategy groups changed; review the explicit mapping')
    records = []
    for group, strategy in strategies.items():
        for index, entry in enumerate(strategy['optimizations']):
            for field in ('actual_improvement', 'actual_speedup', 'initial_elapsed_cycles'):
                if entry.get(field) is not None:
                    raise ValueError(f'Released entry is no longer unmeasured: {group}/{index}/{field}')
            pointer = f'/optimization_strategies/{group}/optimizations/{index}'
            records.append({
                'experience_id': f'kb_prior_{group}_{index:02d}_{entry["technique"]}',
                'evidence_kind': 'expert_prior',
                'measurement_status': 'unmeasured_released_expert_prior',
                'source_task_id': None, 'family': None, 'features': [],
                'action': entry['technique'], 'description': entry['description'],
                # Source gives qualitative guidance, not verified hard dtype,
                # layout, architecture or operator-family compatibility rules.
                'requirements': {},
                'applicability': {
                    'scope': 'generic_gpu_optimization',
                    'validation_status': 'not_validated_on_target',
                    'source_conditions': [
                        {'field': 'primary_bottleneck', 'text': strategy['primary_bottleneck'],
                         'json_pointer': f'/optimization_strategies/{group}/primary_bottleneck'},
                        {'field': 'secondary_characteristics', 'text': strategy['secondary_characteristics'],
                         'json_pointer': f'/optimization_strategies/{group}/secondary_characteristics'},
                        {'field': 'action_description', 'text': entry['description'],
                         'json_pointer': pointer + '/description'},
                    ],
                    'coarse_retrieval_labels': list(STATE_MAP[group]),
                    'mapping_kind': 'KernelRelay heuristic; fine-grained state is not established',
                },
                'diagnosis': {'bottleneck': 'unknown', 'kind': 'released_guidance_not_target_diagnosis'},
                'measured': {key: None for key in MEASUREMENT_FIELDS},
                'code_diff': None,
                'provenance': {
                    'repository': UPSTREAM_REPOSITORY, 'commit': COMMIT,
                    'path': UPSTREAM_PATH, 'file_sha256': source_sha256,
                    'json_pointer': pointer, 'group': group, 'entry_index': index,
                    'technique': entry['technique'], 'license': 'Apache-2.0',
                    'url': f'{UPSTREAM_REPOSITORY}/blob/{COMMIT}/{UPSTREAM_PATH}',
                },
                # Preserve source nulls and defaults exactly. In particular,
                # predicted_speedup=1 and confidence_score=.5 are NOT results.
                'upstream_entry_unmodified': copy.deepcopy(entry),
            })
    return records


def combine_records(measured_records, prior_records):
    """Keep measured IDs and contents byte-equivalent under canonical encoding."""
    if any(r.get('evidence_kind') == 'expert_prior' for r in measured_records):
        raise ValueError('Measured input unexpectedly contains priors')
    records = copy.deepcopy(list(measured_records) + list(prior_records))
    ids = [r['experience_id'] for r in records]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate experience ID')
    return records


class NextVersionBank:
    """Same v1 scoring components, explicit mapped coarse labels for priors.

    This class is not connected to run.py. Eligibility is only a retrieval pool;
    it does not certify that an action preserves the target contract.
    """
    def __init__(self, records, excluded_task_ids=()):
        self._snapshot = json.dumps(copy.deepcopy(records), sort_keys=True)
        self.bank_hash = canonical_hash(records)
        self.excluded_task_ids = tuple(excluded_task_ids)

    @property
    def records(self):
        return json.loads(self._snapshot)

    def retrieve(self, task, diagnosis=None, *, mode='matched', k=2, seed=0):
        if mode not in ('none', 'matched', 'random') or k < 0:
            raise ValueError('Invalid retrieval arguments')
        diagnosis = diagnosis or {}
        query_label = diagnosis.get('bottleneck', 'unknown')
        query_features = set(task.get('features', [])) | set(diagnosis.get('features', []))
        pool, rejected, scores = [], {}, {}
        for record in self.records:
            rid = record['experience_id']
            reasons = compatibility(record, task, self.excluded_task_ids)
            if reasons:
                rejected[rid] = reasons
                continue
            pool.append(record)
            prior = record.get('evidence_kind') == 'expert_prior'
            diagnosis_before = record.get('diagnosis', {})
            labels = (record['applicability']['coarse_retrieval_labels'] if prior
                      else [diagnosis_before.get('bottleneck', 'unknown')])
            match = query_label not in (None, '', 'unknown') and query_label in labels
            observed = record.get('measured', {})
            before, after = observed.get('before_latency_us'), observed.get('after_latency_us')
            gain = 0.0
            if not prior and observed.get('correct') and before and after and min(before, after) > 0:
                gain = max(-1.0, min(1.0, (before - after) / before))
            components = {
                'bottleneck': 4.0 * match,
                'features': float(len(query_features & (set(record.get('features', [])) |
                                                       set(diagnosis_before.get('features', []))))),
                'family': float(task.get('family') is not None and record.get('family') == task['family']),
                'measured_gain': .25 * gain,
            }
            scores[rid] = {'total': sum(components.values()), 'components': components,
                           'evidence_kind': record.get('evidence_kind'),
                           'coarse_labels_considered': labels}
        pool.sort(key=lambda r: r['experience_id'])
        ranked = sorted(pool, key=lambda r: (-scores[r['experience_id']]['total'], r['experience_id']))
        selected = ([] if mode == 'none' else random.Random(seed).sample(pool, min(k, len(pool)))
                    if mode == 'random' else ranked[:k])
        return {'records': selected, 'eligible_ids': [r['experience_id'] for r in pool],
                'rejected': rejected, 'scores': scores, 'ranked_ids': [r['experience_id'] for r in ranked],
                'bank_hash': self.bank_hash, 'mode': mode, 'offline_next_version': True}


def format_evidence(records, max_chars=12000):
    """Integration-ready formatter; never presents expert advice as measurement."""
    packed = []
    for record in records:
        prior = record.get('evidence_kind') == 'expert_prior'
        if prior and any(value is not None for value in record['measured'].values()):
            raise ValueError('Expert prior must not carry measurements')
        keys = ('experience_id', 'evidence_kind', 'source_task_id', 'family', 'action',
                'description', 'requirements', 'diagnosis', 'measured', 'code_diff', 'provenance')
        item = {key: copy.deepcopy(record.get(key)) for key in keys}
        item['evidence_notice'] = (
            'UNMEASURED EXPERT PRIOR. No measured correctness, latency or speedup. '
            'Check the source conditions and target contract before trying this action.' if prior else
            'MEASURED OBSERVATION. Read correctness and available before/after timings; '
            'a failed patch or missing parent timing is not a successful speedup.')
        if prior:
            item['applicability'] = copy.deepcopy(record['applicability'])
        packed.append(item)
    while len(json.dumps(packed, sort_keys=True)) > max_chars:
        changed = False
        for item in packed:
            for key in ('description', 'code_diff'):
                value = item.get(key)
                if isinstance(value, str) and len(value) > 80:
                    item[key] = value[:max(80, len(value) // 2)]
                    item[key + '_truncated'] = True
                    changed = True
        if not changed:
            raise ValueError('Context cap cannot preserve all selected records and evidence fields')
    return json.dumps(packed, sort_keys=True), [r['experience_id'] for r in packed]
