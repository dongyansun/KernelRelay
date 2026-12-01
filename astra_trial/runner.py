#!/usr/bin/env python3
"""Five-round Astra-aligned source/target trials using an external trusted harness.

This module is deliberately separate from the frozen KernelRelay pilot. The
default provider is local HTTP Qwen. Nothing executes when it is imported.
"""
from __future__ import annotations
import argparse
import copy
import difflib
import hashlib
import json
import math
import re
from pathlib import Path
import shlex
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from model_client import ModelClient
from roles_adapter import make_prompt, compact_report, ADAPTATION_NOTES, ASTRA_COMMIT
from evaluation.contracts import specification, cases, SOURCES, ASTRA

DEFAULT_CASES = {
    'source': {'rms': 'rms-fp32-128x4096', 'silu': 'silu-fp16-16x4096', 'merge': 'merge-fp16-512x40x128'},
    'target': {'rms': 'rms-fp32-1024x8192', 'silu': 'silu-fp16-32x8192', 'merge': 'merge-fp16-768x32x256'},
}


class RemoteExecutionUnconfirmed(RuntimeError):
    """Stop the trial if remote GPU execution may still be active."""


class ModelExecutionUnconfirmed(RuntimeError):
    """Stop before GPU timing after any incomplete/failed client request."""


class SearchBudgetExhausted(RuntimeError):
    """No more model calls; retain candidates for independent final validation."""


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def code_hash(code):
    return hashlib.sha256(code.encode()).hexdigest()


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def parse_response(text):
    value = text.strip()
    if value.startswith('```'):
        value = value.split('\n', 1)[1].rsplit('```', 1)[0]
    parsed = json.loads(value)
    if not isinstance(parsed, dict):
        raise ValueError('Expected a JSON object')
    return parsed


def valid_latency(report):
    latency = report.get('latency_us')
    return bool(report.get('correct') is True and isinstance(latency, (int, float))
                and not isinstance(latency, bool) and math.isfinite(latency) and latency > 0)


def task_contract(args):
    contract = specification(args.family, args.contract)
    ids = args.case or [DEFAULT_CASES['source' if args.variant == 'source' else 'target'][args.family]]
    available = {item['case_id']: item for item in cases(args.family)}
    if len(ids) != len(set(ids)) or any(case_id not in available for case_id in ids):
        raise ValueError('Invalid or duplicate case IDs')
    contract['cases'] = [available[case_id] for case_id in ids]
    contract['semantic_contract_id'] = f'astra_pybind:{args.family}:{args.contract}:merge_{args.merge_outputs}'
    contract['dtypes'] = sorted({item['dtype'] for item in contract['cases']})
    contract['gpu_arch'] = 'sm_86'
    contract['language'] = 'cuda_pybind'
    contract['merge_output_policy'] = args.merge_outputs
    contract['suite_policy'] = 'fixed trusted cases shared by both target variants; fresh held-out random inputs'
    contract['fast_math'] = 'Allowed compile flag as in pinned Astra public fixtures; numerical tolerances remain mandatory.'
    return contract


def initial_source(args):
    if args.initial_source:
        return Path(args.initial_source).resolve()
    if args.family == 'rms' and args.contract == 'sgl_full':
        return HERE / 'evaluation/fixtures/rms_v1_sgl_contract.cu'
    return ASTRA / SOURCES[args.family]['v1']


class RemoteEvaluator:
    """Serial SSH transport; the evaluator alone compiles, checks, and measures."""
    def __init__(self, args, output):
        self.args, self.output = args, output
        cohort_id = hashlib.sha256(str(output.resolve()).encode()).hexdigest()[:16]
        self.remote_base = args.remote_root.rstrip('/') + '/results/astra_trial/' + cohort_id + '-' + output.name
        self.calls = 0
        self.compile_seconds = 0.0
        self.evaluator_hash = hashlib.sha256((HERE / 'evaluation/evaluate.py').read_bytes()).hexdigest()
        self.contracts_hash = hashlib.sha256((HERE / 'evaluation/contracts.py').read_bytes()).hexdigest()

    def _ssh(self, argv, *, timeout=None):
        return subprocess.run(['ssh', *self.ssh_options(), self.args.ssh_host, shlex.join(argv)],
                              text=True, capture_output=True, timeout=timeout or self.args.eval_timeout)

    def ssh_options(self):
        options = ['-o', 'BatchMode=yes']
        if self.args.ssh_address:
            options += ['-o', 'HostName=' + self.args.ssh_address,
                        '-o', 'HostKeyAlias=' + self.args.ssh_host.rsplit('@', 1)[-1]]
        return options

    def evaluate(self, code, label, phase):
        self.calls += 1
        directory = self.output / label
        directory.mkdir(parents=True, exist_ok=True)
        local_source = directory / 'candidate.cu'
        local_source.write_text(code)
        remote_dir = self.remote_base + '/' + label
        started = time.monotonic()
        execution = None
        try:
            base = self._ssh(['mkdir', '-p', self.remote_base])
            if base.returncode:
                raise RuntimeError(base.stderr[-2000:])
            # A pre-existing result directory is never reused, including after
            # a previous interrupted process. Parent directories are isolated
            # by the full local cohort path, not just source-rms/target names.
            made = self._ssh(['mkdir', remote_dir])
            if made.returncode:
                raise RuntimeError(made.stderr[-2000:])
            copied = subprocess.run(['scp', '-q', *self.ssh_options(), str(local_source), self.args.ssh_host + ':' + remote_dir + '/candidate.cu'],
                                    text=True, capture_output=True, timeout=60)
            if copied.returncode:
                raise RuntimeError(copied.stderr[-2000:])
            command = ['timeout', '--signal=TERM', '--kill-after=10s', str(self.args.eval_timeout) + 's',
                       self.args.remote_python, self.args.remote_root.rstrip('/') + '/astra_trial/evaluation/evaluate.py',
                       '--family', self.args.family, '--source', remote_dir + '/candidate.cu',
                       '--output', remote_dir, '--phase', phase, '--contract', self.args.contract,
                       '--merge-outputs', self.args.merge_outputs,
                       '--timing-repeats', '3' if phase == 'heldout' else '1',
                       '--order-seed', str(self.args.seed * 1000 + self.calls), '--seed', str(self.args.seed)]
            for case_id in self.args.case:
                command += ['--case', case_id]
            execution = self._ssh(command, timeout=self.args.eval_timeout + 30)
            (directory / 'transport.stdout.txt').write_text(execution.stdout)
            (directory / 'transport.stderr.txt').write_text(execution.stderr)
            if execution.returncode == 255:
                raise RemoteExecutionUnconfirmed('SSH disconnected during GPU execution; remote state requires inspection')
            if execution.returncode in (124, 137):
                raise RuntimeError('Remote evaluation exceeded its bounded timeout and was terminated')
            fetch = subprocess.run(['scp', '-q', *self.ssh_options(), self.args.ssh_host + ':' + remote_dir + '/result.json',
                                    str(directory / 'result.json')], text=True, capture_output=True, timeout=60)
            if fetch.returncode:
                raise RuntimeError('Evaluator result unavailable: ' + fetch.stderr[-1000:])
            report = json.loads((directory / 'result.json').read_text())
            self.validate_report(report, code, phase, remote_dir + '/candidate.cu')
            if execution.returncode and report.get('correct') is True:
                raise RuntimeError('Nonzero evaluator exit cannot certify a valid candidate')
            report['evaluator_returncode'] = execution.returncode
            report['transport_elapsed_s'] = time.monotonic() - started
            report['local_report_path'] = str(directory / 'result.json')
            if report.get('correct') is not True:
                self.add_process_diagnostics(report, execution, directory)
            self.compile_seconds += float(report.get('compile_seconds') or 0)
            dump(directory / 'result.json', report)
            return report
        except RemoteExecutionUnconfirmed:
            raise
        except subprocess.TimeoutExpired as error:
            dump(directory / 'result.json', {'status': 'remote_execution_unconfirmed', 'correct': False,
                'latency_us': None, 'error': str(error), 'requires_remote_process_check_before_resuming': True})
            raise RemoteExecutionUnconfirmed('SSH transport timed out; stop model/GPU work until remote process state is checked') from error
        except (RuntimeError, ValueError) as error:
            report = {'status': 'evaluation_error',
                      'correct': False, 'latency_us': None, 'error': str(error)[-3000:],
                      'correctness_established': False, 'code_sha256': code_hash(code),
                      'transport_elapsed_s': time.monotonic() - started}
            if execution is not None:
                self.add_process_diagnostics(report, execution, directory)
            dump(directory / 'result.json', report)
            return report

    @staticmethod
    def add_process_diagnostics(report, execution, directory):
        """Torch extension subprocess errors may bypass Python compile.log capture."""
        report['compiler_diagnostics'] = {
            'provenance': 'Remote evaluator process stdout/stderr captured by the runner; actual tool output, not an agent diagnosis',
            'stdout_file': str(directory / 'transport.stdout.txt'),
            'stderr_file': str(directory / 'transport.stderr.txt'),
            'evaluator_returncode': execution.returncode,
            'stdout_tail': execution.stdout[-6000:],
            'stderr_tail': execution.stderr[-2000:],
            'stdout_truncated': len(execution.stdout) > 6000,
            'stderr_truncated': len(execution.stderr) > 2000,
        }

    def validate_report(self, report, code, phase, remote_source):
        expected = {'code_sha256': code_hash(code), 'family': self.args.family,
                    'phase': phase, 'contract': self.args.contract,
                    'merge_baseline_outputs': self.args.merge_outputs,
                    'source': remote_source, 'evaluator_sha256': self.evaluator_hash,
                    'contracts_sha256': self.contracts_hash}
        mismatches = [key for key, value in expected.items() if report.get(key) != value]
        requested = set(self.args.case)
        returned = {case['case_id'] for case in report.get('cases', [])}
        if not returned.issubset(requested) or report.get('correct') is True and returned != requested:
            mismatches.append('selected_case_ids')
        capability = report.get('environment', {}).get('capability')
        if report.get('correct') is True and capability != [8, 6]:
            mismatches.append('SM86_hardware_requirement')
        if mismatches:
            raise RuntimeError('Rejected mismatched/stale evaluator report: ' + ', '.join(mismatches))


def load_histories(paths, contract, target_task_id):
    """Only fresh source-split, same interface/semantics/dtype records can pass."""
    implementations, experiences, rejected, fingerprints = [], [], {}, {}
    seen = set()
    target_case_ids = {case['case_id'] for case in contract['cases']}
    allowed_source_id = DEFAULT_CASES['source'][contract['family']]
    allowed_source_cases = [case for case in cases(contract['family']) if case['case_id'] == allowed_source_id]
    allowed_source_hash = canonical_hash(allowed_source_cases)
    for path_string in paths:
        path = Path(path_string)
        raw = path.read_bytes()
        fingerprints[str(path.resolve())] = hashlib.sha256(raw).hexdigest()
        bank = json.loads(raw)
        if (not isinstance(bank, dict) or bank.get('schema') != 'astra_trial_source_bank_v1'
                or bank.get('source_only') is not True or 'implementations' not in bank or 'experiences' not in bank):
            raise ValueError('Expected a fresh Astra-trial source_bank.json, not the old FP32 pilot bank')
        for kind, destination in [('implementations', implementations), ('experiences', experiences)]:
            for record in bank[kind]:
                rid = record['record_id']
                if rid in seen:
                    continue
                seen.add(rid)
                reasons = []
                for key in ('family', 'semantic_contract_id', 'gpu_arch', 'language'):
                    if record.get(key) != contract.get(key):
                        reasons.append(key + '_mismatch')
                if record.get('dtypes') != contract['dtypes']:
                    reasons.append('exact_dtype_set_mismatch')
                if record.get('data_split') != 'source' or record.get('source_task_id') == target_task_id:
                    reasons.append('not_independent_source_split')
                source_cases = record.get('source_cases')
                source_case_ids = {case.get('case_id') for case in source_cases if isinstance(case, dict)} if isinstance(source_cases, list) else set()
                if target_case_ids & source_case_ids:
                    reasons.append('source_target_case_overlap')
                if source_cases != allowed_source_cases:
                    reasons.append('source_case_not_in_fixed_source_allowlist')
                if record.get('source_case_manifest_hash') != allowed_source_hash:
                    reasons.append('unknown_or_mismatched_source_case_hash')
                if record.get('source_task_id') != 'source:' + contract['family'] + ':' + allowed_source_id:
                    reasons.append('source_task_id_not_in_fixed_source_allowlist')
                if record.get('evidence_kind') != 'measured_source_observation':
                    reasons.append('unsupported_evidence_kind')
                if reasons:
                    rejected[rid] = reasons
                else:
                    destination.append(copy.deepcopy(record))
    return implementations, experiences, rejected, fingerprints


def code_features(code):
    """Syntactic features only; these are not measured performance bottlenecks."""
    patterns = {'shared_memory': r'__shared__', 'warp_shuffle': r'__shfl',
                'vectorized_types': r'\b(?:float[24]|half2|__half2|__nv_bfloat162)\b',
                'block_sync': r'__syncthreads', 'grid_stride': r'gridDim',
                'exponential': r'\b(?:expf|__expf|exp2f|__exp2f)\b',
                'reciprocal_sqrt': r'\brsqrtf\b', 'loop': r'\bfor\s*\('}
    return sorted(name for name, pattern in patterns.items() if re.search(pattern, code))


def retrieval_query(code, report):
    return {'bottleneck': 'unknown', 'evidence_source': 'No NCU counters; latency is not a hardware bottleneck diagnosis',
            'features': code_features(code), 'feature_kind': 'syntactic code features',
            'current_correct': report.get('correct'),
            'current_latency_us': report.get('latency_us') if valid_latency(report) else None,
            'current_status': report.get('status')}


def retrieve_context(implementations, experiences, k=2, query=None, allow_experiences=True, include_implementation=True):
    # Source shapes differ from targets: source timings rank evidence only and
    # are never substituted for target measurements. No bottleneck is invented.
    eligible_impl = [r for r in implementations if r.get('measured', {}).get('correct') is True]
    chosen_impl = sorted(eligible_impl, key=lambda r: r['record_id'])[:1]
    query = query or {'bottleneck': 'unknown', 'features': []}
    def score(record):
        m = record.get('measured', {})
        before, after = m.get('before_latency_us'), m.get('after_latency_us')
        correct = m.get('correct') is True
        gain = (before - after) / before if correct and before and after and min(before, after) > 0 else None
        overlap = len(set(query.get('features', [])) & set(record.get('diagnosis', {}).get('features', [])))
        return (int(correct), overlap, gain if gain is not None else -1.0)
    ranked = sorted(experiences, key=lambda r: (-score(r)[0], -score(r)[1], -score(r)[2], r['record_id']))
    selected = (chosen_impl if include_implementation else []) + (ranked[:k] if allow_experiences else [])
    packed = []
    for record in selected:
        item = copy.deepcopy(record)
        item['transfer_notice'] = ('Measured only on the declared SOURCE cases. Source latency/gain does not establish target speedup. '
                                   'Adapt the implementation to the trusted target contract and revalidate.')
        if 'code_diff' in item and len(item['code_diff']) > 3000:
            item['code_diff'] = item['code_diff'][:3000]
            item['code_diff_truncated'] = True
        packed.append(item)
    return packed, {
        'selected_ids': [r['record_id'] for r in selected],
        'implementation_eligible_ids': [r['record_id'] for r in eligible_impl],
        'experience_eligible_ids': [r['record_id'] for r in experiences],
        'query': query, 'experiences_enabled_after_valid_initial_or_current_evaluation': allow_experiences,
        'source_implementation_included': include_implementation,
        'policy': 'one compatible validated source best implementation; transitions ranked lexicographically by correctness, code-feature overlap, observed source relative gain; no hardware bottleneck inference',
        'experience_scores': {r['record_id']: {'correct': bool(score(r)[0]), 'code_feature_overlap': score(r)[1],
                                             'source_relative_gain': score(r)[2]} for r in experiences},
    }


def make_transition(contract, task_id, parent, child, action, summary, round_number, source_split):
    before = parent['report'].get('latency_us') if valid_latency(parent['report']) else None
    after = child['report'].get('latency_us') if valid_latency(child['report']) else None
    record = {key: copy.deepcopy(contract[key]) for key in ('family', 'semantic_contract_id', 'gpu_arch', 'language', 'dtypes')}
    record.update({
        'kind': 'experience', 'evidence_kind': 'measured_source_observation' if source_split else 'target_local_observation',
        'data_split': 'source' if source_split else 'target', 'source_task_id': task_id,
        'source_cases': contract['cases'], 'source_case_manifest_hash': canonical_hash(contract['cases']),
        'parent_version': parent['version'], 'child_version': child['version'],
        'parent_code_sha256': code_hash(parent['code']), 'child_code_sha256': code_hash(child['code']),
        'round': round_number, 'action': action, 'description': summary,
        'diagnosis': retrieval_query(parent['code'], parent['report']),
        'code_diff': ''.join(difflib.unified_diff(parent['code'].splitlines(True), child['code'].splitlines(True),
                                               fromfile=parent['version'] + '.cu', tofile=child['version'] + '.cu')),
        'measured': {'correct': child['report'].get('correct') is True, 'before_latency_us': before,
                     'after_latency_us': after, 'parent_report': parent['report'].get('local_report_path'),
                     'child_report': child['report'].get('local_report_path'),
                     'measurement_design': 'separate CUDA-event evaluations, not paired randomized timing'},
        'description_is_model_authored': True,
    })
    record['record_id'] = 'astra_exp_' + canonical_hash(record)[:20]
    return record


def run_trial(args, client=None, evaluator=None):
    # Defaults preserve existing callers and historical baseline behavior.
    args.debate = getattr(args, 'debate', False)
    args.token_budget = getattr(args, 'token_budget', 0)
    args.search_seconds = getattr(args, 'search_seconds', 0)
    contract = task_contract(args)
    args.case = [item['case_id'] for item in contract['cases']]
    task_id = ('source' if args.variant == 'source' else 'target') + ':' + args.family + ':' + ','.join(args.case)
    source_path = initial_source(args)
    seed_code = source_path.read_text()
    if args.variant != 'relay' and args.historical_bank:
        raise ValueError('Historical banks may only be supplied to Relay; source and Astra-style receive none')
    if args.variant == 'relay' and not args.historical_bank:
        raise ValueError('Relay requires fresh source banks')
    loaded = load_histories(args.historical_bank, contract, task_id)
    implementations, experiences, rejected, fingerprints = loaded
    evidence, selection = retrieve_context(implementations, experiences, args.retrieval_k, allow_experiences=False)
    if args.variant == 'relay' and not selection['implementation_eligible_ids']:
        raise ValueError('Relay has no compatible validated source implementation')
    if args.describe_only:
        return {'contract': contract, 'initial_source': str(source_path), 'initial_code_sha256': code_hash(seed_code),
                'historical_selection': selection, 'rejected_history': rejected, 'notes': ADAPTATION_NOTES}
    output = Path(args.output).resolve()
    if (output / 'result.json').exists() or (output / 'config.json').exists():
        raise ValueError('Output directory already contains a trial; use a new directory')
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    client = client or ModelClient(provider='http', model=args.model, base_url=args.base_url,
                                  log_dir=output / 'calls', temperature=args.temperature,
                                  max_tokens=args.max_output_tokens, timeout=args.model_timeout)
    evaluator = evaluator or RemoteEvaluator(args, output)
    configuration = {**vars(args), 'task_id': task_id, 'contract_specification': contract,
                     'initial_source': str(source_path), 'initial_code_sha256': code_hash(seed_code),
                     'bank_fingerprints': fingerprints, 'upstream_astra_commit': ASTRA_COMMIT,
                     'method_label': 'Astra-aligned Qwen source-reuse trial; not strict Astra reproduction',
                     'public_expert_priors': 'omitted from all variants in this narrow source-reuse comparison',
                     'adaptations': ADAPTATION_NOTES,
                     'five_rounds_definition': 'one strategist proposal, one code generation/compile attempt, correctness and timing reviews per round; repairs consume rounds'}
    configuration['deliberation'] = 'proposal -> critic -> strategist response -> coder' if args.debate else 'proposal -> coder'
    configuration['budget_policy'] = 'same candidate cap and soft token/time dispatch thresholds; final validation excluded; actual costs retained'
    configuration['artifact_sha256'] = {
        str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in [Path(__file__), HERE / 'roles_adapter.py', HERE / 'evaluation/evaluate.py',
                     HERE / 'evaluation/contracts.py', HERE / 'protocol.md', ROOT / 'model_client.py',
                     ROOT / 'inference/provenance.json']
        if path.exists()}
    model_provenance_path = ROOT / 'inference/provenance.json'
    model_provenance = json.loads(model_provenance_path.read_text()) if model_provenance_path.exists() else {}
    metadata = {
        'run_id': output.name, 'model': args.model, 'provider': 'http',
        'model_revision': model_provenance.get('model_revision'),
        'quantization': 'Q4_K_M' if 'Q4_K_M' in model_provenance.get('model_file', '') else None,
        'protocol_hash': configuration['artifact_sha256'].get('astra_trial/protocol.md'),
        'controller_hash': configuration['artifact_sha256']['astra_trial/runner.py'],
        'evaluator_hash': configuration['artifact_sha256']['astra_trial/evaluation/evaluate.py'],
        'contracts_hash': configuration['artifact_sha256']['astra_trial/evaluation/contracts.py'],
        'model_client_hash': configuration['artifact_sha256']['model_client.py'],
        'roles_adapter_sha256': configuration['artifact_sha256']['astra_trial/roles_adapter.py'],
        'task_manifest_hash': canonical_hash(DEFAULT_CASES),
        'task_contract_sha256': canonical_hash(contract),
        'initial_code_sha256': code_hash(seed_code),
        'debate': args.debate,
        'search_budget': {'candidates': args.rounds, 'tokens': args.token_budget,
                          'seconds': args.search_seconds, 'threshold_kind': 'soft_between_operations'},
        'source_case_ids': sorted({case['case_id'] for record in implementations + experiences
                                   for case in record['source_cases']}),
        'decoding': {'temperature': args.temperature, 'max_output_tokens': args.max_output_tokens,
                     'response_format': 'json_object'},
        'reference_label': 'SGLang sgl_kernel; contract=' + args.contract + '; merge_outputs=' + args.merge_outputs,
        'contract': args.contract,
        'measurement_scope': 'complete Python extension/API call between individual CUDA events; clones outside RMS timing',
        'final_measurement_protocol': {'paired_repetitions': 3, 'warmups_per_repetition': 20,
            'samples_per_repetition': 100, 'aggregation': 'median of per-repetition mean latency_us',
            'correctness': 'fresh phase-separated and repetition-separated heldout inputs'},
    }
    configuration['report_metadata'] = metadata
    dump(output / 'config.json', configuration)
    dump(output / 'historical_retrieval.json', {**selection, 'rejected': rejected, 'bank_fingerprints': fingerprints})
    history, transitions, versions, previous_reviews = [], [], [], {}
    stop_reason = 'candidate_limit'

    def budget_reason():
        if args.token_budget and client.total_tokens >= args.token_budget:
            return 'token_budget'
        if args.search_seconds and time.monotonic() - started >= args.search_seconds:
            return 'time_budget'
        return None

    def abort_run(status, error, stage):
        failure = {**metadata, 'phase': 'source' if args.variant == 'source' else 'astra_development',
            'variant': args.variant, 'family': args.family, 'task_id': task_id, 'cases': args.case,
            'repeat': args.repeat, 'decoding_seed': args.seed, 'status': status, 'correct': False,
            'rounds_requested': args.rounds, 'rounds_completed': len(history),
            'generated_candidates': max(0, len(versions) - 1), 'model_calls': client.calls,
            'tokens': client.total_tokens if client.usage_complete else None,
            'usage_complete': client.usage_complete, 'elapsed_s': time.monotonic() - started,
            'evaluation_calls': evaluator.calls, 'compile_seconds': evaluator.compile_seconds,
            'error': str(error), 'failed_stage': stage, 'safe_to_continue_without_process_check': False,
            'historical_bank_fingerprints': fingerprints,
            'source_task_ids': sorted({r['source_task_id'] for r in implementations + experiences})}
        dump(output / 'result.json', failure)
        dump(output / 'history.json', history)
        dump(output / 'transitions.json', transitions)

    def ask(role, **kwargs):
        reason = budget_reason()
        if reason:
            raise SearchBudgetExhausted(reason)
        prompt = make_prompt(role, contract=contract, evidence=evidence, **kwargs)
        try:
            answer = client.call(prompt, role=role, seed=args.seed + client.calls)
        except Exception as error:
            abort_run('model_execution_unconfirmed', error, role)
            raise ModelExecutionUnconfirmed('Model call failed; stop before further model/GPU calls until server state is checked') from error
        # A malformed response after a completed request is an ordinary round
        # failure, unlike an interrupted request whose inference may still run.
        return parse_response(answer['text'])

    def evaluate(code, label, phase):
        try:
            return evaluator.evaluate(code, label, phase)
        except RemoteExecutionUnconfirmed as error:
            abort_run('remote_execution_unconfirmed', error, label)
            raise

    initial_report = evaluate(seed_code, 'v1', 'qualification')
    if not valid_latency(initial_report):
        failed = {**metadata, 'phase': 'source' if args.variant == 'source' else 'astra_development',
                  'variant': args.variant, 'family': args.family, 'task_id': task_id,
                  'repeat': args.repeat, 'decoding_seed': args.seed, 'status': 'initial_qualification_failed',
                  'correct': False, 'rounds_requested': args.rounds, 'rounds_completed': 0,
                  'model_calls': 0, 'tokens': 0, 'initial_report': initial_report,
                  'reason': 'Both comparison arms require a common qualified initial implementation; no model calls issued.'}
        dump(output / 'result.json', failed)
        raise RuntimeError('Initial implementation failed qualification; inspect result.json before model/GPU work continues')
    current = {'version': 'v1', 'code': seed_code, 'report': initial_report}
    versions.append(current)
    saw_valid_initial_or_current = valid_latency(initial_report)
    all_selected_ids = set()
    for round_number in range(1, args.rounds + 1):
        if budget_reason():
            stop_reason = budget_reason()
            break
        version = f'v{round_number + 1}'
        saw_valid_initial_or_current = saw_valid_initial_or_current or valid_latency(current['report'])
        evidence, selection = retrieve_context(implementations, experiences, args.retrieval_k,
            query=retrieval_query(current['code'], current['report']), allow_experiences=saw_valid_initial_or_current,
            include_implementation=round_number == 1)
        all_selected_ids.update(selection['selected_ids'])
        dump(output / (version + '-retrieval.json'), selection)
        event = {'round': round_number, 'version': version, 'parent_version': current['version'],
                 'parent_code_sha256': code_hash(current['code']), 'errors': [], 'selected_evidence_ids': selection['selected_ids']}
        suggestions = {}
        try:
            suggestions = ask('strategist', version=version, base_version=current['version'], code=current['code'],
                              report=current['report'], previous_reviews=previous_reviews)
            dump(output / (version + '-strategy.json'), suggestions)
            if args.debate:
                proposal = suggestions
                critique = ask('critic', version=version, base_version=current['version'],
                               code=current['code'], report=current['report'], suggestions=proposal)
                dump(output / (version + '-critique.json'), critique)
                suggestions = ask('strategist', version=version, base_version=current['version'],
                    code=current['code'], report=current['report'], previous_reviews={
                        **previous_reviews, 'debate': {'proposal': proposal, 'critique': critique,
                        'instruction': 'Respond to each substantive objection. Revise or defend the proposal with reasoning; choose one final edit. Agreement is not validation.'}})
                dump(output / (version + '-debate-resolution.json'), suggestions)
                event['debate_verdict'] = critique.get('verdict')
        except SearchBudgetExhausted as error:
            stop_reason = str(error)
            break
        except ModelExecutionUnconfirmed:
            raise
        except Exception as error:
            event['errors'].append({'stage': 'strategist', 'error': str(error)})
            suggestions = {'suggestions': 'Use the actual compiler/correctness/timing reports to propose one safe optimization or repair.'}
        try:
            candidate = ask('coder', version=version, base_version=current['version'], code=current['code'],
                            report=current['report'], suggestions=suggestions)
            source = candidate.get('code')
            if not isinstance(source, str) or not source.strip():
                raise ValueError('Code generator did not return complete source')
            dump(output / (version + '-generation.json'), candidate)
            report = evaluate(source, version, 'search')
            child = {'version': version, 'code': source, 'report': report}
            versions.append(child)
            transition = make_transition(contract, task_id, current, child, candidate.get('action', 'unspecified'),
                                         candidate.get('change_summary', ''), round_number, args.variant == 'source')
            transition['provenance'] = {'initial_astra_commit': ASTRA_COMMIT, 'initial_source': str(source_path),
                                       'model': args.model, 'run_config': str(output / 'config.json')}
            transition['record_id'] = 'astra_exp_' + canonical_hash({k: v for k, v in transition.items() if k != 'record_id'})[:20]
            transitions.append(transition)
            event.update({'status': report.get('status'), 'correct': report.get('correct'),
                          'latency_us': report.get('latency_us'), 'code_sha256': code_hash(source),
                          'agent_reported_evidence_ids_used': candidate.get('evidence_ids_used', []),
                          'source_report': report.get('local_report_path')})
            # Astra follows the latest numbered candidate, including failures;
            # the next round can repair it. Archive-based best-first is not used.
            current = child
            previous_reviews = {}
            for role in ('tester', 'benchmarker'):
                try:
                    review = ask(role, version=version, base_version=version, code=source, report=report)
                    previous_reviews[role] = review
                    dump(output / (version + '-' + role + '.json'), review)
                except ModelExecutionUnconfirmed:
                    raise
                except SearchBudgetExhausted as error:
                    stop_reason = str(error)
                    break
                except Exception as error:
                    event['errors'].append({'stage': role, 'error': str(error)})
        except (RemoteExecutionUnconfirmed, ModelExecutionUnconfirmed):
            raise
        except SearchBudgetExhausted as error:
            stop_reason = str(error)
            break
        except Exception as error:
            event.update(status='generation_failed', correct=False, latency_us=None)
            event['errors'].append({'stage': 'coder_or_evaluator', 'error': str(error)})
            # No new source exists; retain the last concrete version rather
            # than pretending a nonexistent numbered version was generated.
        event.update(tokens=client.total_tokens, model_calls=client.calls, elapsed_s=time.monotonic() - started)
        history.append(event)
        dump(output / 'history.json', history)
        dump(output / 'transitions.json', transitions)
        dump(output / 'result.partial.json', {'variant': args.variant, 'family': args.family,
             'rounds_completed': len(history), 'model_calls': client.calls, 'tokens': client.total_tokens,
             'elapsed_s': time.monotonic() - started, 'status': 'running'})
    search_elapsed_s = time.monotonic() - started
    # A fresh held-out evaluation independently confirms the best search result.
    eligible = sorted((v for v in versions if valid_latency(v['report'])), key=lambda v: v['report']['latency_us'])
    winner, heldout = None, None
    for candidate in eligible:
        checked = evaluate(candidate['code'], 'heldout-' + candidate['version'], 'heldout')
        if valid_latency(checked):
            winner, heldout = candidate, checked
            break
    result = {
        **metadata,
        'phase': 'source' if args.variant == 'source' else 'astra_development', 'repeat': args.repeat, 'decoding_seed': args.seed,
        'variant': args.variant, 'family': args.family, 'task_id': task_id, 'cases': args.case,
        'method_label': configuration['method_label'], 'model': args.model, 'provider': 'http',
        'rounds_requested': args.rounds, 'rounds_completed': len(history),
        'stop_reason': stop_reason, 'search_elapsed_s': search_elapsed_s,
        'correct_generated_candidates': sum(valid_latency(v['report']) for v in versions[1:]),
        'generated_candidates': len(versions) - 1, 'model_calls': client.calls,
        'tokens': client.total_tokens if client.usage_complete else None,
        'usage_complete': client.usage_complete, 'elapsed_s': time.monotonic() - started,
        'evaluation_calls': evaluator.calls, 'compile_seconds': evaluator.compile_seconds,
        'correct': winner is not None, 'status': 'complete' if winner is not None else 'no_valid_candidate',
        'initial_latency_us': initial_report.get('latency_us') if valid_latency(initial_report) else None,
        'best_version': winner['version'] if winner else None,
        'best_search_latency_us': winner['report']['latency_us'] if winner else None,
        'best_latency_us': heldout['latency_us'] if heldout else None,
        'optimized_latency_us': heldout['latency_us'] if heldout else None,
        'baseline_latency_us': heldout.get('baseline_latency_us') if heldout else None,
        'speedup': heldout.get('baseline_latency_us') / heldout['latency_us']
            if heldout and heldout.get('baseline_latency_us') else None,
        'best_code_sha256': code_hash(winner['code']) if winner else None,
        'heldout_report': heldout, 'historical_bank_fingerprints': fingerprints,
        'historical_selected_ids': sorted(all_selected_ids),
        'source_task_ids': sorted({r['source_task_id'] for r in implementations + experiences}),
        'artifact_sha256': configuration['artifact_sha256'],
        'task_contract_sha256': canonical_hash(contract),
        'controller_sha256': configuration['artifact_sha256']['astra_trial/runner.py'],
        'roles_adapter_sha256': configuration['artifact_sha256']['astra_trial/roles_adapter.py'],
        'evaluator_sha256': configuration['artifact_sha256']['astra_trial/evaluation/evaluate.py'],
        'initial_code_sha256': code_hash(seed_code),
        'final_timing_policy': 'three paired repetitions; median of per-repetition means; fresh heldout correctness inputs',
        'comparison_scope': 'source implementation plus source experience together; does not isolate their separate effects',
    }
    if winner:
        (output / 'best.cu').write_text(winner['code'])
    if args.variant == 'source':
        best_records = []
        if winner:
            implementation = {key: copy.deepcopy(contract[key]) for key in ('family', 'semantic_contract_id', 'gpu_arch', 'language', 'dtypes')}
            implementation.update({'kind': 'implementation', 'evidence_kind': 'measured_source_observation',
                'data_split': 'source', 'source_task_id': task_id, 'source_cases': contract['cases'],
                'source_case_manifest_hash': canonical_hash(contract['cases']),
                'code': winner['code'], 'code_sha256': code_hash(winner['code']), 'version': winner['version'],
                'measured': {'correct': True, 'latency_us': heldout['latency_us'],
                             'report': heldout.get('local_report_path')},
                'provenance': {'initial_astra_commit': ASTRA_COMMIT, 'initial_source': str(source_path),
                               'model': args.model, 'run_config': str(output / 'config.json')}})
            implementation['record_id'] = 'astra_impl_' + canonical_hash(implementation)[:20]
            best_records.append(implementation)
        dump(output / 'source_bank.json', {'schema': 'astra_trial_source_bank_v1', 'implementations': best_records,
                                          'experiences': transitions, 'source_run': str(output),
                                          'model': args.model, 'source_only': True})
    dump(output / 'result.json', result)
    return result


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--family', choices=['rms', 'silu', 'merge'], required=True)
    p.add_argument('--variant', choices=['source', 'astra_style', 'relay'], required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--case', action='append', default=[])
    p.add_argument('--initial-source')
    p.add_argument('--historical-bank', action='append', default=[])
    p.add_argument('--contract', choices=['astra_public', 'sgl_full'], default='sgl_full')
    p.add_argument('--merge-outputs', choices=['preallocated', 'public'], default='preallocated')
    p.add_argument('--rounds', type=int, default=5)
    p.add_argument('--debate', action='store_true', help='One critic/rebuttal exchange before each generated candidate')
    p.add_argument('--token-budget', type=int, default=0, help='Soft total-token dispatch threshold; 0 disables')
    p.add_argument('--search-seconds', type=float, default=0, help='Soft search wall-time threshold; 0 disables')
    p.add_argument('--retrieval-k', type=int, default=2)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--repeat', type=int, default=0)
    p.add_argument('--model', default='kernelrelay-qwen3-coder-q4km')
    p.add_argument('--base-url', default='http://127.0.0.1:18080/v1')
    p.add_argument('--temperature', type=float, default=.6)
    p.add_argument('--max-output-tokens', type=int, default=4096)
    p.add_argument('--model-timeout', type=int, default=600)
    p.add_argument('--ssh-host', default='user@gpu-host')
    p.add_argument('--ssh-address', help='Optional resolved IP; original hostname remains the SSH host-key alias')
    p.add_argument('--remote-root', default='/path/to/kernelrelay')
    p.add_argument('--remote-python', default='python3')
    p.add_argument('--eval-timeout', type=int, default=600)
    p.add_argument('--describe-only', action='store_true')
    return p


if __name__ == '__main__':
    args = parser().parse_args()
    if args.rounds < 1 or args.retrieval_k < 0 or args.token_budget < 0 or args.search_seconds < 0:
        raise ValueError('Rounds must be positive and retrieval-k nonnegative')
    print(json.dumps(run_trial(args), indent=2))
