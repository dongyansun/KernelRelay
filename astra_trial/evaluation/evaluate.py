#!/usr/bin/env python3
"""Trusted Torch-extension evaluator for the public Astra fixture suite.

Timing and shapes follow the pinned public scripts; added independent input
seeds, output/immutability checks, full-state qualification, and raw JSON logs
are explicitly reported. This evaluator never substitutes a synthetic SGL
baseline and never modifies an upstream fixture to make it pass.
"""
from __future__ import annotations
import argparse
import contextlib
import fcntl
import hashlib
import importlib.metadata
import inspect
import json
import os
from pathlib import Path
import random
import statistics
import time
import traceback

from contracts import ASTRA, ROOT, UPSTREAM_COMMIT, EXPORTS, FLAGS, SOURCES, TEST_SCRIPTS, cases, specification


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False))
    temp.replace(path)


def package_version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def load_baseline(family):
    import sgl_kernel
    names = {'rms': ['sgl_fused_add_rmsnorm', 'fused_add_rmsnorm'],
             'silu': ['silu_and_mul'], 'merge': ['merge_state']}[family]
    name = next((name for name in names if callable(getattr(sgl_kernel, name, None))), None)
    if name is None:
        raise RuntimeError(f'Installed sgl_kernel lacks required {family} API: {names}')
    fn = getattr(sgl_kernel, name)
    module_file = inspect.getsourcefile(fn)
    try:
        signature = str(inspect.signature(fn))
    except (TypeError, ValueError):
        signature = 'unavailable'
    return fn, {'version': package_version('sgl-kernel'), 'module': sgl_kernel.__file__,
                'export': name, 'signature': signature, 'function_source': module_file,
                'function_source_sha256': digest(module_file) if module_file else None}


def load_candidate(source, output, torch):
    from torch.utils.cpp_extension import load
    arch = os.environ.get('TORCH_CUDA_ARCH_LIST', '.'.join(map(str, torch.cuda.get_device_capability())))
    os.environ.setdefault('TORCH_CUDA_ARCH_LIST', arch)
    os.environ.setdefault('MAX_JOBS', '2')
    identity = {'code': digest(source), 'torch': torch.__version__, 'cuda': torch.version.cuda,
                'arch': arch, 'flags': FLAGS, 'CXX': os.environ.get('CXX'),
                'CUDA_HOME': os.environ.get('CUDA_HOME')}
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    build = Path(__file__).resolve().parent / 'build_cache' / key
    build.mkdir(parents=True, exist_ok=True)
    canonical = build / 'candidate.cu'
    if not canonical.exists():
        canonical.write_bytes(Path(source).read_bytes())
    elif digest(canonical) != identity['code']:
        raise RuntimeError('Extension cache source hash mismatch')
    start = time.monotonic()
    # cpp_extension's own lock protects compilation; stdout/stderr are saved
    # by the parent process as well as here for Python-level build messages.
    with (output / 'compile.log').open('w') as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        module = load(name='astra_trial_' + key[:20], sources=[str(canonical)],
                      extra_cuda_cflags=FLAGS, build_directory=str(build), verbose=True)
    return module, {'compile_load_seconds': time.monotonic()-start,
                    'extension_identity': identity, 'extension_cache_key': key,
                    'build_directory': str(build), 'extension_binary': module.__file__,
                    'extension_binary_sha256': digest(module.__file__)}


def dtype_for(torch, name):
    return {'fp32': torch.float32, 'fp16': torch.float16, 'bf16': torch.bfloat16}[name]


def inputs_for(torch, case, seed, distribution='normal'):
    generator = torch.Generator(device='cuda').manual_seed(seed)
    def normal(shape):
        return torch.randn(*shape, device='cuda', dtype=torch.float32, generator=generator)
    family, shape = case['family'], case['shape']
    dtype = dtype_for(torch, case['dtype'])
    if family == 'rms':
        b, d = shape
        x, r, w = normal((b, d)), normal((b, d)), normal((d,))
        if distribution == 'zero':
            x.zero_(); r.zero_()
        if distribution == 'cancellation':
            r = -x + normal((b, d))*1e-3
        return [x, r, w]
    if family == 'silu':
        b, d = shape
        x = normal((b, d)).to(dtype)
        g = normal((b,d) if distribution=='independent_rows' else (d,)).to(dtype)
        if distribution == 'zero':
            x.zero_()
        if distribution == 'signed_large':
            x = (x.float()*20).to(dtype)
        gate = g if distribution=='independent_rows' else g.unsqueeze(0).expand(b,d)
        return [torch.cat([x, gate], dim=-1).contiguous()]
    n, h, d = shape
    va, vb = normal((n, h, d)).to(dtype), normal((n, h, d)).to(dtype)
    sa, sb = normal((n, h)), normal((n, h))
    if distribution == 'shifted_scores':
        sa += 80.; sb += 80.
    if distribution == 'separated_scores':
        sa += 40.; sb -= 40.
    return [va, sa, vb, sb]


def oracle(torch, case, inputs):
    family = case['family']
    if family == 'rms':
        x, r, w = inputs
        z = x + r  # Preserve FP32 residual-add rounding before FP64 reduction.
        zd = z.double()
        y = zd * torch.rsqrt((zd*zd).mean(-1, keepdim=True)+1e-5) * w.double()
        return [y.float(), z]
    if family == 'silu':
        x = inputs[0]
        d = case['shape'][-1]
        a, g = x[:, :d].double(), x[:, d:].double()
        return [(a/(1+torch.exp(-a))*g).to(x.dtype)]
    va, sa, vb, sb = inputs
    a, b = sa.double(), sb.double()
    m = torch.maximum(a, b)
    wa, wb = torch.exp2(a-m), torch.exp2(b-m)
    denominator = wa + wb
    y = (wa[..., None]*va.double()+wb[..., None]*vb.double())/denominator[..., None]
    return [y.to(va.dtype), (torch.log2(denominator)+m).float()]


def compare(torch, actual, expected, rtol, atol):
    a, b = actual.float(), expected.float()
    finite = bool(torch.isfinite(a).all()) and bool(torch.isfinite(b).all())
    diff = (a-b).abs()
    return {'ok': finite and bool(torch.allclose(a, b, rtol=rtol, atol=atol)),
            'finite': finite, 'max_abs': float(diff.max()) if finite else None,
            'max_rel': float((diff/torch.maximum(a.abs(), b.abs()).clamp_min(1e-12)).max()) if finite else None,
            'rtol': rtol, 'atol': atol}


def output_tolerances(case):
    if case['family'] == 'rms':
        return [(1e-5, 1e-6), (1e-5, 1e-6)]
    tolerance = (1e-2, 5e-3) if case['dtype'] == 'fp16' else (2e-2, 1e-2)
    return [tolerance, (1e-6, 1e-6)] if case['family'] == 'merge' else [tolerance]


def prepare_call(torch, case, original, fn, *, baseline=False, merge_outputs='public'):
    """Allocate/clone before events, except the public SGL merge allocation."""
    family = case['family']
    inputs = [x.clone() for x in original]
    if family == 'rms':
        def invoke():
            fn(*inputs, 1e-5, False)
            return [inputs[0], inputs[1]]
        return invoke, inputs
    if family == 'silu':
        output = torch.full(case['shape'], float('nan'), dtype=inputs[0].dtype, device='cuda')
        def invoke():
            result = fn(inputs[0], output)
            if baseline and result is not None and result.data_ptr() != output.data_ptr():
                raise RuntimeError('SGL SiLU did not honor supplied output buffer')
            return [output]
        return invoke, inputs
    va, sa, vb, sb = inputs
    vout, sout = torch.full_like(va, float('nan')), torch.full_like(sa, float('nan'))
    def invoke():
        if baseline and merge_outputs == 'public':
            result = fn(va, sa, vb, sb, None, None)
            if not isinstance(result, (tuple, list)) or len(result) != 2:
                raise RuntimeError('SGL merge_state must return (v_out, s_out)')
            return list(result)
        result = fn(va, sa, vb, sb, vout, sout)
        if baseline and result is not None:
            if not isinstance(result, (tuple, list)) or len(result)!=2 or any(a.data_ptr()!=b.data_ptr() for a,b in zip(result,(vout,sout))):
                raise RuntimeError('SGL merge_state did not honor supplied output buffers')
        return [vout, sout]
    return invoke, inputs


def validate_case(torch, case, inputs, candidate, baseline, contract, merge_outputs):
    expected = oracle(torch, case, inputs)
    candidate_call, candidate_inputs = prepare_call(torch, case, inputs, candidate)
    baseline_call, baseline_inputs = prepare_call(torch, case, inputs, baseline, baseline=True, merge_outputs=merge_outputs)
    baseline_out = baseline_call()
    candidate_out = candidate_call()
    torch.cuda.synchronize()
    tolerances = output_tolerances(case)
    comparisons = [compare(torch, a, b, *tol) for a,b,tol in zip(candidate_out,baseline_out,tolerances)]
    candidate_oracle = [compare(torch, a, b, *tol) for a,b,tol in zip(candidate_out,expected,tolerances)]
    baseline_oracle = [compare(torch, a, b, *tol) for a,b,tol in zip(baseline_out,expected,tolerances)]
    family = case['family']
    unchanged_indices = [2] if family == 'rms' else list(range(len(inputs)))
    candidate_immutable = all(torch.equal(inputs[i], candidate_inputs[i]) for i in unchanged_indices)
    baseline_immutable = all(torch.equal(inputs[i], baseline_inputs[i]) for i in unchanged_indices)
    # Public RMS only compares input, and its fixture implementation leaves the
    # residual unchanged. Report the full SGL state separately, never hide it.
    count = 1 if family == 'rms' else len(comparisons)
    public_correct = all(x['ok'] for x in comparisons[:count]) and candidate_immutable
    strict_correct = all(x['ok'] for x in comparisons) and candidate_immutable
    public_state = public_correct and (family != 'rms' or torch.equal(inputs[1], candidate_inputs[1]))
    oracle_correct = all(x['ok'] for x in candidate_oracle[:count])
    baseline_oracle_correct = all(x['ok'] for x in baseline_oracle) and baseline_immutable
    valid = (strict_correct if contract == 'sgl_full' else public_state) and oracle_correct and baseline_oracle_correct
    return {'correct': bool(valid), 'public_correct': bool(public_correct),
            'public_fixture_state_correct': bool(public_state), 'strict_correct': bool(strict_correct),
            'oracle_correct': bool(oracle_correct), 'baseline_oracle_correct': bool(baseline_oracle_correct),
            'candidate_inputs_preserved': bool(candidate_immutable), 'baseline_inputs_preserved': bool(baseline_immutable),
            'candidate_vs_sgl': comparisons, 'candidate_vs_oracle': candidate_oracle,
            'sgl_vs_oracle': baseline_oracle}


def benchmark(torch, case, inputs, fn, baseline=False, merge_outputs='public', warmups=20, repetitions=100):
    # Match public timing: reset in-place RMS inputs outside the timed interval;
    # other families reuse input/output tensors. Candidate wrapper work is timed.
    reusable = None if case['family']=='rms' else prepare_call(torch, case, inputs, fn, baseline=baseline, merge_outputs=merge_outputs)[0]
    def ready():
        return prepare_call(torch, case, inputs, fn, baseline=baseline, merge_outputs=merge_outputs)[0] if case['family']=='rms' else reusable
    for _ in range(warmups):
        ready()()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repetitions):
        call = ready()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        outputs = call()
        end.record()
        torch.cuda.synchronize()
        samples.append(float(start.elapsed_time(end))*1000.)
        del outputs
    return {'mean_us': statistics.mean(samples), 'median_us': statistics.median(samples),
            'std_us': statistics.pstdev(samples), 'min_us': min(samples), 'max_us': max(samples),
            'warmups': warmups, 'repetitions': repetitions, 'samples_us': samples}


def evaluate(family, source, output, phase='search', contract='sgl_full', merge_outputs='preallocated', case_ids=None, validate_only=False, timing_repeats=None, order_seed=123, seed_offset=0):
    started = time.monotonic()
    timing_repeats = (3 if phase=='heldout' else 1) if timing_repeats is None else timing_repeats
    if timing_repeats < 1:
        raise ValueError('timing_repeats must be positive')
    output = Path(output).resolve(); output.mkdir(parents=True, exist_ok=True)
    source = Path(source).resolve()
    result = {'family': family, 'phase': phase, 'contract': contract, 'source': str(source),
              'code_sha256': digest(source), 'correct': False, 'status': 'initializing',
              'latency_us': None, 'baseline_latency_us': None, 'cases': [],
              'upstream_commit': UPSTREAM_COMMIT, 'public_test_script_sha256': digest(ASTRA/TEST_SCRIPTS[family]),
              'specification': specification(family, contract), 'merge_baseline_outputs': merge_outputs,
              'measurement_scope': 'complete Python extension/API call between individual CUDA events; clones outside RMS timing',
              'aggregate': 'arithmetic mean across selected cases; each case uses median of per-repetition mean latencies',
              'timing_repeats': timing_repeats, 'timing_order_seed': order_seed,
              'validation_seed_offset': seed_offset, 'validation_phase_separated': True,
              'evaluator_sha256': digest(__file__), 'contracts_sha256': digest(Path(__file__).with_name('contracts.py'))}
    try:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA-enabled PyTorch and a GPU are required')
        baseline, baseline_meta = load_baseline(family)
        result['environment'] = {'torch': torch.__version__, 'torch_cuda': torch.version.cuda,
                                 'gpu': torch.cuda.get_device_name(), 'capability': torch.cuda.get_device_capability(),
                                 'sgl_kernel': baseline_meta}
        suite = [c for c in cases(family) if not case_ids or c['case_id'] in case_ids]
        if not suite or case_ids and set(case_ids)-{c['case_id'] for c in suite}:
            raise ValueError('Unknown or empty case selection')
        if any(c['dtype']=='bf16' for c in suite) and not torch.cuda.is_bf16_supported():
            raise RuntimeError('BF16 requested but unsupported; no FP16 substitution permitted')
        result['status'] = 'compiling'
        dump(output/'result.partial.json', result)
        extension, compilation = load_candidate(source, output, torch)
        result.update(compilation); result['compile_seconds'] = compilation['compile_load_seconds']
        candidate = getattr(extension, EXPORTS[family])
        seed = {'qualification': 123, 'search': 797, 'heldout': 987643}[phase] + seed_offset*10000019
        distributions = ['normal']
        if phase == 'heldout':
            distributions += {'rms': ['zero','cancellation'], 'silu': ['zero','signed_large','independent_rows'],
                              'merge': ['shifted_scores','separated_scores']}[family]
        # GPU evaluation is serialized across trial evaluator processes. The
        # orchestrator must also keep model generation outside this interval.
        with open('/tmp/kernelrelay-gpu-evaluation.lock','a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            for index, case in enumerate(suite):
                row = dict(case); row['validation'] = []
                for validation_repeat in range(timing_repeats if phase=='heldout' else 1):
                    for offset, distribution in enumerate(distributions):
                        inputs = inputs_for(torch, case, seed+index*1009+offset*104729+validation_repeat*1000003, distribution)
                        check = validate_case(torch, case, inputs, candidate, baseline, contract, merge_outputs)
                        row['validation'].append({'distribution': distribution, 'validation_repeat': validation_repeat, **check})
                        del inputs
                for name in ['correct','public_correct','strict_correct','oracle_correct','baseline_oracle_correct']:
                    row[name] = all(v[name] for v in row['validation'])
                if not validate_only:
                    inputs = inputs_for(torch, case, 12345+index)
                    row['timing_order'] = []
                    measurements = {'baseline': [], 'candidate': []}
                    for repeat in range(timing_repeats):
                        order = ['baseline','candidate']
                        random.Random(order_seed+index*1009+repeat*104729).shuffle(order)
                        row['timing_order'].append(order)
                        for implementation in order:
                            if implementation=='candidate' and not row['correct']:
                                continue
                            if implementation=='baseline' and not row['baseline_oracle_correct']:
                                continue
                            fn = baseline if implementation=='baseline' else candidate
                            timing = benchmark(torch,case,inputs,fn,baseline=implementation=='baseline',merge_outputs=merge_outputs)
                            measurements[implementation].append(timing)
                    for implementation, raw in measurements.items():
                        if raw:
                            samples = [value for repetition in raw for value in repetition['samples_us']]
                            row[implementation+'_timing'] = {
                                'latency_us': statistics.median(r['mean_us'] for r in raw),
                                'aggregation': 'median of per-repetition means',
                                'mean_us': statistics.mean(samples), 'std_us': statistics.pstdev(samples),
                                'repeat_means_us': [r['mean_us'] for r in raw], 'repeats': raw}
                    if 'candidate_timing' in row and 'baseline_timing' in row:
                        row['speedup'] = row['baseline_timing']['latency_us']/row['candidate_timing']['latency_us']
                    del inputs
                result['cases'].append(row)
                dump(output/'result.partial.json', result)
        result['correct'] = all(c['correct'] for c in result['cases'])
        result['public_correct'] = all(c['public_correct'] for c in result['cases'])
        result['strict_correct'] = all(c['strict_correct'] for c in result['cases'])
        result['status'] = 'valid' if result['correct'] else 'incorrect'
        if all('baseline_timing' in c for c in result['cases']):
            result['baseline_latency_us'] = statistics.mean(c['baseline_timing']['latency_us'] for c in result['cases'])
        if result['correct'] and not validate_only:
            result['latency_us'] = statistics.mean(c['candidate_timing']['latency_us'] for c in result['cases'])
            result['speedup'] = result['baseline_latency_us']/result['latency_us']
    except Exception as exc:
        result['status'] = 'failed'; result['error'] = f'{type(exc).__name__}: {exc}'
        (output/'error.log').write_text(traceback.format_exc())
    finally:
        result['elapsed_s'] = time.monotonic()-started
        dump(output/'result.json',result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--family', choices=list(EXPORTS), required=True)
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument('--source'); sources.add_argument('--fixture', choices=['v1','ultimate'])
    parser.add_argument('--output', required=True)
    parser.add_argument('--phase', choices=['qualification','search','heldout'], default='search')
    parser.add_argument('--contract', choices=['astra_public','sgl_full'], default='sgl_full')
    parser.add_argument('--merge-outputs', choices=['public','preallocated'], default='preallocated')
    parser.add_argument('--case', action='append', dest='case_ids')
    parser.add_argument('--validate-only', action='store_true')
    parser.add_argument('--timing-repeats', type=int)
    parser.add_argument('--order-seed', type=int, default=123)
    parser.add_argument('--seed', type=int, default=0, help='Run seed offset; validation phases and repetitions remain separated')
    args = parser.parse_args()
    source = args.source or ASTRA/SOURCES[args.family][args.fixture]
    result = evaluate(args.family,source,args.output,args.phase,args.contract,args.merge_outputs,args.case_ids,args.validate_only,args.timing_repeats,args.order_seed,args.seed)
    print(json.dumps({k: result.get(k) for k in ['family','phase','status','correct','public_correct','strict_correct','latency_us','baseline_latency_us','error']}))
    return 0 if result['status'] in ['valid','incorrect'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
