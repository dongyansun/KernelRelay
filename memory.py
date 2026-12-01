"""KernelRelay's auditable, frozen historical memory adapters.

Reuses KernelBlaster's OptimizationEntry and StateProfile dataclasses verbatim
by importing its pinned, dependency-light database module. Retrieval policy and
cross-task isolation below are KernelRelay additions, not a reproduction of the
upstream learned/LLM state matcher. In particular, upstream LLMInterface mock
fallbacks are never called.
Upstream: NVlabs/KernelBlaster 84237f91a391971e566cd9066bfb7e9514e957ee,
Apache-2.0; see vendor/KernelBlaster/LICENSE.
"""
from __future__ import annotations
import copy
import difflib
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import random
import sys
from dataclasses import asdict
from typing import Any

ROOT = Path(__file__).resolve().parent


def _load_upstream():
    name = '_kernelrelay_upstream_kernelblaster_database'
    if name in sys.modules:
        return sys.modules[name]
    path = ROOT / 'vendor/KernelBlaster/src/kernelblaster/agents/database.py'
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f'Cannot load pinned KernelBlaster database from {path}')
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_upstream = _load_upstream()
OptimizationEntry = _upstream.OptimizationEntry
StateProfile = _upstream.StateProfile


def canonical_hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def _record_id(record: dict) -> str:
    return str(record.get('experience_id', record.get('implementation_id', record.get('id', canonical_hash(record)[:16]))))


def _features(item: dict) -> set[str]:
    values = item.get('features', item.get('code_features', []))
    return {str(x) for x in values}


def compatibility(record: dict, task: dict, excluded_task_ids=()) -> list[str]:
    """Return explicit exclusion reasons; missing prerequisites are not passes."""
    reasons = []
    origin = record.get('source_task_id', record.get('origin_task_id', record.get('task_id')))
    excluded = set(excluded_task_ids) | {task.get('task_id')}
    if origin is not None and origin in excluded:
        reasons.append('target_task_leakage')
    requirements = record.get('requirements', {})
    for key in ('dtype', 'layout', 'language', 'gpu_arch', 'family'):
        expected = requirements.get(key)
        if expected is None:
            continue
        actual = task.get(key)
        allowed = expected if isinstance(expected, list) else [expected]
        if actual not in allowed:
            reasons.append(f'{key}:requires={allowed!r},actual={actual!r}')
    needed = set(requirements.get('features', []))
    if not needed.issubset(_features(task)):
        reasons.append(f'missing_features:{sorted(needed - _features(task))}')
    if requirements.get('contiguous') is True and task.get('contiguous') is not True:
        reasons.append('requires_contiguous')
    if requirements.get('allow_fast_math') is True and task.get('allow_fast_math') is not True:
        reasons.append('requires_fast_math_permission')
    multiple = requirements.get('width_multiple')
    width = task.get('width', (task.get('shape') or [None])[-1])
    if multiple and (width is None or width % multiple != 0):
        reasons.append(f'width_not_multiple_of_{multiple}')
    minimum = requirements.get('min_compute_capability')
    if minimum:
        actual = task.get('compute_capability')
        if actual is None or tuple(map(int, str(actual).split('.'))) < tuple(map(int, str(minimum).split('.'))):
            reasons.append('compute_capability_requirement')
    if record.get('evidence_kind') == 'synthetic':
        reasons.append('synthetic_experience_not_allowed')
    return reasons


class _FrozenBank:
    def __init__(self, records, excluded_task_ids=()):
        # Canonical serialized records prevent accidental alias mutation and make
        # exact per-run copies and bank fingerprints reproducible.
        snapshot = copy.deepcopy(list(records))
        ids = [_record_id(r) for r in snapshot]
        if len(ids) != len(set(ids)):
            raise ValueError('Historical bank has duplicate record IDs')
        self._snapshot = json.dumps(snapshot, sort_keys=True)
        self.bank_hash = canonical_hash(snapshot)
        self.excluded_task_ids = tuple(excluded_task_ids)

    @property
    def records(self):
        return json.loads(self._snapshot)

    @classmethod
    def load(cls, path, **kwargs):
        text = Path(path).read_text()
        records = json.loads(text) if text.lstrip().startswith('[') else [json.loads(x) for x in text.splitlines() if x.strip()]
        return cls(records, **kwargs)

    def _pool(self, task):
        pool, rejected = [], {}
        for record in self.records:
            reasons = compatibility(record, task, self.excluded_task_ids)
            if reasons:
                rejected[_record_id(record)] = reasons
            else:
                pool.append(record)
        pool.sort(key=_record_id)
        return pool, rejected


class ImplementationBank(_FrozenBank):
    def retrieve(self, task, k=3):
        if k < 0:
            raise ValueError('k must be nonnegative')
        pool, rejected = self._pool(task)
        scores = {}
        for r in pool:
            components = {
                'family': 4.0 * (r.get('family') == task.get('family') and task.get('family') is not None),
                'dtype': 1.0 * (r.get('dtype') == task.get('dtype') and task.get('dtype') is not None),
                'layout': 1.0 * (r.get('layout') == task.get('layout') and task.get('layout') is not None),
                'features': float(len(_features(r) & _features(task))),
            }
            scores[_record_id(r)] = {'total': sum(components.values()), 'components': components}
        ranked = sorted(pool, key=lambda r: (-scores[_record_id(r)]['total'], _record_id(r)))
        return {'records': ranked[:k], 'eligible_ids': [_record_id(r) for r in pool], 'rejected': rejected, 'scores': scores, 'bank_hash': self.bank_hash}


class ExperienceBank(_FrozenBank):
    def retrieve(self, task, diagnosis=None, mode='matched', k=2, seed=0):
        if mode not in ('none', 'random', 'matched'):
            raise ValueError(f'Unknown retrieval mode: {mode}')
        if k < 0:
            raise ValueError('k must be nonnegative')
        diagnosis = diagnosis or {}
        pool, rejected = self._pool(task)
        scores = {}
        bottleneck = diagnosis.get('bottleneck', diagnosis.get('primary_bottleneck', 'unknown'))
        query_features = _features(task) | _features(diagnosis)
        for r in pool:
            before = r.get('diagnosis', {})
            prior_bottleneck = before.get('bottleneck', before.get('primary_bottleneck', r.get('bottleneck', 'unknown')))
            match = bottleneck not in (None, '', 'unknown') and bottleneck == prior_bottleneck
            measured = r.get('measured', {})
            before_us = measured.get('before_latency_us')
            after_us = measured.get('after_latency_us')
            gain = 0.0
            if measured.get('correct') and before_us and after_us and before_us > 0 and after_us > 0:
                gain = max(-1.0, min(1.0, (before_us - after_us) / before_us))
            components = {
                'bottleneck': 4.0 * match,
                'features': float(len(query_features & (_features(r) | _features(before)))),
                'family': 1.0 * (r.get('family') == task.get('family') and task.get('family') is not None),
                'measured_gain': 0.25 * gain,
            }
            scores[_record_id(r)] = {'total': sum(components.values()), 'components': components}
        if mode == 'none':
            selected = []
        elif mode == 'random':
            selected = random.Random(seed).sample(pool, min(k, len(pool)))
        else:
            selected = sorted(pool, key=lambda r: (-scores[_record_id(r)]['total'], _record_id(r)))[:k]
        return {
            'records': selected, 'eligible_ids': [_record_id(r) for r in pool],
            'rejected': rejected, 'scores': scores, 'bank_hash': self.bank_hash,
            'mode': mode, 'random_seed': seed if mode == 'random' else None,
            'ranking_identifiable': len(pool) > min(k, len(pool)),
        }


def optimization_entry(record):
    """Build the actual upstream schema while keeping measured/predicted distinct."""
    measured = record.get('measured', {})
    before, after = measured.get('before_latency_us'), measured.get('after_latency_us')
    valid = measured.get('correct') and before and after and min(before, after) > 0
    return OptimizationEntry(
        technique=record.get('action', 'unspecified'),
        description=record.get('description', ''),
        category=record.get('diagnosis', {}).get('bottleneck', 'unknown'),
        predicted_improvement=None,
        actual_improvement=100.0 * (before - after) / before if valid else None,
        actual_speedup=before / after if valid else None,
        usage_count=1,
    )


def state_profile(diagnosis):
    """No measured bottleneck is fabricated when diagnosis is unavailable."""
    return StateProfile(
        state_name=diagnosis.get('bottleneck', 'unknown'),
        primary_bottleneck=diagnosis.get('bottleneck', 'unknown'),
        secondary_characteristics=list(diagnosis.get('features', [])),
        performance_signature=diagnosis.get('summary', ''),
        context_description=diagnosis.get('evidence_source', 'not supplied'),
        relative_patterns={'diagnosis_kind': diagnosis.get('kind', 'hypothesis')},
    )


def record_transition(task, parent, child, action, diagnosis=None, *, description='', requirements=None, cost=None):
    """Create one measured historical observation; caller controls source split.

    parent/child carry code and latency_us; child must explicitly carry correct.
    Missing timing stays missing rather than being interpreted as a regression.
    """
    before = parent.get('latency_us')
    after = child.get('latency_us')
    correct = bool(child.get('correct', False))
    if before is not None and (not math.isfinite(before) or before <= 0):
        raise ValueError('Invalid parent latency')
    if after is not None and (not math.isfinite(after) or after <= 0):
        raise ValueError('Invalid child latency')
    old_code, new_code = parent.get('code', ''), child.get('code', '')
    patch = ''.join(difflib.unified_diff(old_code.splitlines(keepends=True), new_code.splitlines(keepends=True), fromfile='parent.cu', tofile='child.cu'))
    r = {
        'source_task_id': task['task_id'], 'family': task.get('family'),
        'dtype': task.get('dtype'), 'layout': task.get('layout'), 'gpu_arch': task.get('gpu_arch'),
        'action': action, 'description': description, 'features': sorted(_features(task)),
        'requirements': copy.deepcopy(requirements or {}), 'diagnosis': copy.deepcopy(diagnosis or {'bottleneck': 'unknown'}),
        'code_diff': patch, 'parent_code_hash': hashlib.sha256(old_code.encode()).hexdigest(),
        'child_code_hash': hashlib.sha256(new_code.encode()).hexdigest(),
        'parent_candidate_id': parent.get('candidate_id'), 'child_candidate_id': child.get('candidate_id'),
        'measured': {'before_latency_us': before, 'after_latency_us': after, 'correct': correct,
                     'failure': child.get('failure'), 'parent_report': parent.get('report_path'), 'child_report': child.get('report_path')},
        'cost': copy.deepcopy(cost or {}), 'evidence_kind': 'measured',
    }
    r['experience_id'] = 'exp_' + canonical_hash(r)[:20]
    r['upstream_optimization_entry'] = asdict(optimization_entry(r))
    return r
